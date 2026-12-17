"""Task-incremental CIFAR-100. Checkpoints are written between tasks."""

import argparse
import copy
import json
import logging
import math
import os
import time
from pathlib import Path

import torch
from tqdm import tqdm
from torch.nn import functional as F
from spikingjelly.activation_based import functional
from dagsnn.backbone import GraphSNN
from dagsnn.data import build_tasks, make_train_loader, make_test_loader, stop_loader
from dagsnn.energy import Meter, effective
from dagsnn.graph import make_dag
from dagsnn.metrics import continual_metrics
from dagsnn.router import Router
from dagsnn.utils import resolve_device, pick_lif_backend, seed_everything, save_json, setup_logger


def config(argv=None):
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    p.add_argument("--steps", type=int, choices=(5, 10, 20), default=10)
    defaults = dict(
        tasks=0,
        seed=0,
        graph_seed=0,
        nodes=30,
        p=0.25,
        T=4,
        dim=128,
        hidden=128,
        rho=0.5,
        initial=0.5,
        rho_edge=0.5,
        prior=0.3,
        adapt=0.5,
        margin=0.1,
        alpha=1.0,
        sim_low=0.0,
        sim_high=1.0,
        epochs=40,
        batch_size=64,
        eval_batch_size=128,
        probe=128,
        lr=0.001,
        wd=0.0001,
        workers=0 if os.name == "nt" else 4,
        train_limit=0,
        test_limit=0,
        device="auto",
        data_root="data",
        out_dir="",
        tag="main",
        resume="",
    )
    for key, value in defaults.items():
        p.add_argument("--" + key.replace("_", "-"), type=type(value), default=value, help=key)
    p.add_argument("--lif-backend", choices=["auto", "torch", "cupy"], default="auto")
    for flag in ("amp", "smoke", "fake-data", "no-progress"):
        p.add_argument("--" + flag, action="store_true")
    c = p.parse_args(argv)
    if c.smoke:
        c.nodes, c.dim, c.hidden, c.epochs, c.p = 6, 32, 24, 1, 0.65
        c.train_limit, c.test_limit, c.probe, c.batch_size, c.eval_batch_size = 48, 24, 16, 16, 24
    if not (
        -1 <= c.sim_low < c.sim_high <= 1
        and 0 <= c.tasks <= c.steps
        and 0 < c.initial <= c.rho <= 1
        and 0 < c.rho_edge <= 1
        and 0 <= c.p <= 1
        and 0 <= c.adapt <= 1
        and min(c.alpha, c.margin, c.train_limit, c.test_limit, c.workers) >= 0
        and min(c.T, c.dim, c.hidden, c.probe, c.epochs, c.batch_size, c.eval_batch_size, c.lr) > 0
    ):
        p.error("Invalid task count, budget or training configuration")
    if c.fake_data and not (c.train_limit and c.test_limit):
        p.error("Use --fake-data with --smoke or explicit dataset limits")
    prefix = "check_" if c.smoke or c.fake_data or c.train_limit or c.test_limit else ""
    if not c.out_dir:
        c.out_dir = (
            str(Path(c.resume).parent) if c.resume else f"runs/{prefix}{c.tag}_s{c.steps}_seed{c.seed}"
        )
    return c


def jaccard(x, y):
    return float((x & y).sum() / (x | y).sum().clamp_min(1))


class Experiment:
    def __init__(self, c):
        self.cfg = c
        self.path = Path(c.out_dir)
        self.path.mkdir(parents=True, exist_ok=True)
        if not c.resume and any((self.path / f).exists() for f in ["results.json", "checkpoint.pt"]):
            raise FileExistsError("Run already exists; change --tag or use --resume")
        self.log = setup_logger(self.path / "log.txt").info
        self.log("Configuration: %s", json.dumps(vars(c), sort_keys=True))
        self.device = resolve_device(c.device)
        self.amp = c.amp and self.device.type == "cuda"
        seed_everything(c.seed)
        backend = pick_lif_backend(self.device, c.lif_backend)
        spec = make_dag(c.nodes, p=c.p, seed=c.graph_seed)
        self.net = GraphSNN(spec, c.steps, 100 // c.steps, c.T, c.dim, backend=backend).to(self.device)
        self.router = Router(self.net, c).to(self.device)
        data = build_tasks(c)
        self.train = data["train_sets"]
        self.test = [make_test_loader(ds, c, self.device.type == "cuda") for ds in data["test_sets"]]
        self.result = dict(
            version=2,
            config=vars(c),
            graph=dict(preds=spec.preds, sinks=spec.sinks),
            params=self.net.parameter_count(),
            router_params=sum(p.numel() for p in self.router.parameters()),
            records=[],
            acc_matrix=[],
            backend=backend,
            device=str(self.device),
        )
        h = c.hidden
        router_macs = (
            len(self.router.parents) * 9 * h * h + self.net.n_ch * h + self.net.n_e * (2 * h * h + h)
        )
        self.result["router_mj_per_route"] = router_macs * 4.6e-9
        if c.resume:
            state = torch.load(c.resume, map_location=self.device, weights_only=True)
            prev = state["results"]
            runtime = {
                "workers",
                "device",
                "resume",
                "out_dir",
                "tasks",
                "data_root",
                "eval_batch_size",
                "lif_backend",
                "no_progress",
            }
            mismatch = [k for k, v in vars(c).items() if k not in runtime and prev["config"].get(k) != v]
            if mismatch:
                raise ValueError(f"Checkpoint settings differ: {mismatch}")
            self.net.load_state_dict(state["net"])
            self.router.load_state_dict(state["router"])
            self.result.update(prev, config=vars(c), backend=backend, device=str(self.device))
            self.result.update(continual_metrics(prev["acc_matrix"]))
            self.log("Resumed %s: %d tasks completed", c.resume, len(prev["records"]))
        gpu = torch.cuda.get_device_name(self.device) if self.device.type == "cuda" else "CPU"
        self.log(
            "Torch %s | %s (%s), LIF %s, AMP %s, output %s",
            torch.__version__,
            self.device,
            gpu,
            backend,
            self.amp,
            self.path,
        )
        self.log(
            "Network %d params, router %d, %d nodes, %d gates, %d classes/task",
            self.result["params"],
            self.result["router_params"],
            c.nodes,
            self.net.n_e,
            self.net.n_classes,
        )

    def probe_images(self, t):
        # Use train pixels only, without stochastic crop/flip or retaining old images.
        ds = copy.copy(self.train[t].base.dataset)
        if not self.cfg.fake_data:
            ds.transform = self.test[t].dataset.base.dataset.transform
        idx = self.train[t].base.indices
        order = torch.randperm(len(idx), generator=torch.Generator().manual_seed(self.cfg.seed + t))
        return torch.stack([ds[idx[j]][0] for j in order[: self.cfg.probe].tolist()]).to(self.device)

    @torch.no_grad()
    def prototype(self, x, t):
        self.net.eval()
        self.net.set_gains(*self.router.route(t), hard=True)
        features = []
        for batch in x.split(self.cfg.eval_batch_size):
            features.append(self.net(batch, t, hard=True, features=True))
            functional.reset_net(self.net)
        return F.normalize(torch.cat(features).mean(0), dim=0)

    @torch.no_grad()
    def calibrate(self, probe, t, ch, edge):
        # Estimate fresh-row BN statistics on the final hard subgraph only.
        m = self.net.train()
        m.set_gains(ch, edge, hard=True)
        bn = [layer.bn for layer in m.masked_modules]
        prior = [layer.momentum for layer in bn]
        seen = 0
        for x in probe.split(self.cfg.batch_size):
            seen += len(x)
            for layer in bn:
                layer.momentum = len(x) / seen
            m(x, t, hard=True)
            functional.reset_net(m)
        for layer, value in zip(bn, prior):
            layer.momentum = value

    def fit(self, t):
        c, m, r = self.cfg, self.net, self.router
        seed_everything(c.seed + 1009 * t)
        probe = self.probe_images(t)
        sim = (
            torch.stack([self.prototype(probe, i) @ r.proto[i] for i in range(t)])
            if t
            else probe.new_empty(0)
        )
        r.allocate(t, sim)
        self.log(
            "Task %d/%d | train %d test %d | cosine %s | new channels/layer %d..%d",
            t + 1,
            c.steps,
            len(self.train[t]),
            len(self.test[t].dataset),
            [round(v, 4) for v in sim.tolist()],
            int(r.budget[t, 0].min()),
            int(r.budget[t, 0].max()),
        )
        m.begin_task()
        m.train()
        loader = make_train_loader(self.train[t], c, self.device.type == "cuda")
        params = list(m.parameters()) + list(r.parameters())
        # A fresh optimizer per task prevents momentum updates of frozen rows.
        opt = torch.optim.Adam(params, lr=c.lr)
        scaler = torch.amp.GradScaler("cuda", enabled=self.amp)
        rows = [
            (p, mask.view(view), decay)
            for layer in m.masked_modules
            for p, mask, decay, view in layer.masked_params()
        ]
        current = torch.arange(c.steps, device=self.device) == t
        rows.extend(
            (p, current.view(-1, *([1] * (p.ndim - 1))), False)
            for p in (m.readout.weight, m.readout.bias, r.task)
        )
        epochs = []
        for epoch in range(c.epochs):
            start = time.perf_counter()
            sums = torch.zeros(3, device=self.device)
            n = 0
            if self.device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(self.device)
            bar = tqdm(
                loader,
                desc=f"Task {t+1}/{c.steps} epoch {epoch+1}/{c.epochs}",
                disable=c.no_progress,
                dynamic_ncols=True,
                unit="batch",
                mininterval=0.5,
                ascii=True,
                bar_format="{desc} {percentage:3.0f}%|{bar}| {n_fmt}/{total_fmt} [{elapsed} elapsed, ETA {remaining}, {rate_fmt}{postfix}]",
            )
            for it, (x, y, _) in enumerate(bar):
                x, y = x.to(self.device), y.to(self.device)
                progress = (epoch + it / len(loader)) / c.epochs
                lr = c.lr * (0.01 + 0.99 * (1 + math.cos(math.pi * progress)) / 2)
                opt.param_groups[0]["lr"] = lr
                opt.zero_grad(set_to_none=True)
                scores = r.scores(t + 1)
                m.set_gains(*r.route(t, 0.2 * (0.25**progress), scores))
                reg = r.loss(t, scores)
                with torch.autocast(self.device.type, enabled=self.amp):
                    logits = m(x, t)
                    ce = F.cross_entropy(logits, y)
                scaler.scale(ce + c.alpha * reg).backward()
                scaler.unscale_(opt)
                with torch.no_grad():
                    for p, mask, decay in rows:
                        if p.grad is not None:
                            if decay:
                                p.grad.add_(p, alpha=c.wd)
                            p.grad.mul_(mask)
                torch.nn.utils.clip_grad_norm_(params, 5.0, error_if_nonfinite=not self.amp)
                scaler.step(opt)
                scaler.update()
                functional.reset_net(m)
                n += len(y)
                sums += torch.stack(
                    [ce.detach() * len(y), reg.detach() * len(y), (logits.argmax(1) == y).sum()]
                )
                if not c.no_progress and (it == 0 or (it + 1) % 10 == 0 or it + 1 == len(loader)):
                    avg_ce, avg_reg, avg_acc = (sums / n).tolist()
                    bar.set_postfix_str(
                        f"loss={avg_ce+c.alpha*avg_reg:.3f} acc={100*avg_acc:.1f}%", refresh=False
                    )
            ce, reg, acc = (sums / n).tolist()
            if not math.isfinite(ce + reg):
                raise FloatingPointError("Non-finite loss; check learning rate / AMP")
            seconds = time.perf_counter() - start
            ips = n / seconds
            peak = (
                torch.cuda.max_memory_allocated(self.device) / 2**30
                if self.device.type == "cuda"
                else 0.0
            )
            epochs.append(
                dict(
                    ce=ce,
                    margin=reg,
                    loss=ce + c.alpha * reg,
                    acc=acc,
                    ips=ips,
                    seconds=seconds,
                    lr=lr,
                    peak_gib=peak,
                    scale=scaler.get_scale(),
                )
            )
            self.log(
                "Task %d epoch %d/%d CE %.4f margin %.4f train %.2f%% %.1f img/s | %.2fs lr %.3g peak %.2f GiB scale %.0f",
                t + 1,
                epoch + 1,
                c.epochs,
                ce,
                reg,
                acc * 100,
                ips,
                seconds,
                lr,
                peak,
                scaler.get_scale(),
            )
        stop_loader(loader)
        with torch.no_grad():
            ch, edge = r.route(t)
            self.calibrate(probe, t, ch, edge)
            active, stats = m.finalize_task(ch, edge)
            active, edges = effective(m, active, edge)
            r.record(t, ch, edge, active)
            r.proto[t] = self.prototype(probe, t)
            if not bool(r.proto[t].any()):
                self.log("WARNING: zero prototype for task %d; inspect firing rates", t + 1)
            fresh = active & (r.owner.flatten() == t)
            return dict(
                epochs=epochs,
                similarity=sim.tolist(),
                calibrated=r.calibrated(sim).tolist(),
                budget=r.budget[t].tolist(),
                channels=active.nonzero().flatten().tolist(),
                edges=edges.nonzero().flatten().tolist(),
                fresh=fresh.nonzero().flatten().tolist(),
                used=m.used_channel_ratio(),
                alive=m.plan["alive"][1:],
                **{**stats, "active_edges": int(edges.sum())},
            )

    @torch.no_grad()
    def test_task(self, i, measure=False, full=False):
        m = self.net.eval()
        if full:
            m.set_full_gains()
            ch = torch.ones(m.n_ch, dtype=torch.bool, device=self.device)
        else:
            ch, edge = self.router.route(i)
            m.set_gains(ch, edge, hard=True)
            ch, edge = effective(m, ch, edge)
        meter = Meter(m, ch) if measure else None
        hits = n = 0
        for x, y, _ in self.test[i]:
            logits = m(x.to(self.device), i, hard=True)
            functional.reset_net(m)
            hits += (logits.argmax(1) == y.to(self.device)).sum()
            n += len(y)
        energy = meter.finish(n) if measure else None
        if measure and energy["nonbinary"]:
            raise RuntimeError(f'Non-binary intermediate conv inputs: {energy["nonbinary"]}')
        if full:
            return energy
        ref = self.result["records"][i]
        out = dict(acc=float(hits / n), energy=energy)
        for name, mask in [("channels", ch), ("edges", edge)]:
            base = torch.zeros_like(mask)
            base[ref[name]] = True
            out[name + "_iou"] = jaccard(base, mask)
            out[name] = mask.nonzero().flatten().tolist()
        return out

    def run(self):
        c, res = self.cfg, self.result
        started = time.perf_counter()
        if c.resume and len(res["records"]) >= (c.tasks or c.steps):
            # Recover a missing/stale JSON if interrupted between the two atomic writes.
            save_json(res, str(self.path / "results.json"))
            self.log("Requested tasks already complete. Restored results.json.")
            return
        for t in range(len(res["records"]), c.tasks or c.steps):
            task_start = time.perf_counter()
            rec = self.fit(t)
            res["records"].append(rec)
            measure = (c.steps == 10 or c.smoke) and t + 1 == (c.tasks or c.steps)
            rec["eval"] = []
            for i in range(t + 1):
                v = self.test_task(i, measure)
                rec["eval"].append(v)
                self.log(
                    "After %d test %d: %.2f%% | Jaccard channels %.4f edges %.4f",
                    t + 1,
                    i + 1,
                    v["acc"] * 100,
                    v["channels_iou"],
                    v["edges_iou"],
                )
            if measure:
                rec["full"] = []
                for i, v in enumerate(rec["eval"]):
                    ref = self.test_task(i, True, True)
                    rec["full"].append(ref)
                    e = v["energy"]
                    self.log(
                        "Energy task %d: Eq2 %.5f event %.5f full-event %.5f mJ/image, nonbinary %.3g",
                        i + 1,
                        e["adr_mj"],
                        e["event_mj"],
                        ref["event_mj"],
                        e["nonbinary"],
                    )
            row = [v["acc"] for v in rec["eval"]]
            res["acc_matrix"].append(row)
            res.update(continual_metrics(res["acc_matrix"]))
            rec["seconds"] = time.perf_counter() - task_start
            self.log(
                "Elapsed %.1fs | frozen %.2f%% | BWT %.2f forgetting %.2f pp",
                rec["seconds"],
                rec["used"] * 100,
                res.get("bwt", 0),
                res.get("forgetting", 0),
            )
            self.log(
                "Task %d final avg %.2f%%, new %d reused %d, alive %d",
                t + 1,
                res["aac"],
                rec["new_channels"],
                rec["reused_channels"],
                rec["alive_graph_nodes"],
            )
            tmp = self.path / "checkpoint.tmp"
            torch.save(
                dict(results=res, net=self.net.state_dict(), router=self.router.state_dict()), tmp
            )
            os.replace(tmp, self.path / "checkpoint.pt")
            save_json(res, str(self.path / "results.json"))
            self.log("Saved checkpoint.pt and results.json after task %d", t + 1)
        self.log(
            "Finished in %.1fs this session | AAC %.2f%%", time.perf_counter() - started, res["aac"]
        )


if __name__ == "__main__":
    try:
        Experiment(config()).run()
    except (Exception, KeyboardInterrupt):
        logger = logging.getLogger("dagsnn")
        if logger.handlers:
            logger.exception("Run interrupted; resume from the last completed task.")
        raise
