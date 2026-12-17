import tempfile
import unittest
from pathlib import Path
import torch
from train import config, Experiment
from dagsnn.router import margin, select
from dagsnn.metrics import continual_metrics
from dagsnn.graph import make_dag
from dagsnn.backbone import GraphSNN
from dagsnn.router import Router
from spikingjelly.activation_based import functional
from report import collect
from dagsnn.utils import setup_logger
from contextlib import contextmanager


@contextmanager
def temporary_run():
    with tempfile.TemporaryDirectory() as tmp:
        try:
            yield tmp
        finally:
            setup_logger()


class BinaryTests(unittest.TestCase):
    def test_routing_gradients_and_hard_plan(self):
        torch.manual_seed(15)
        cfg = config(["--smoke", "--device", "cpu"])
        model = GraphSNN(make_dag(cfg.nodes, p=1.0), 10, 10, T=cfg.T, dim=cfg.dim)
        router = Router(model, cfg)
        router.allocate(0, torch.empty(0))
        x = torch.randn(8, 3, 32, 32)
        ch, edge = router.route(0, 0.15)
        self.assertTrue(((ch == 0) | (ch == 1)).all() and ((edge == 0) | (edge == 1)).all())
        model.set_gains(ch, edge)
        for layer in model.masked_modules:
            layer.bn.momentum = 1.0
        torch.nn.functional.cross_entropy(model(x, 0), torch.arange(8)).backward()
        for block in [router.edge, router.channel, router.gru]:
            norm = sum(p.grad.abs().sum() for p in block.parameters())
            self.assertTrue(torch.isfinite(norm) and norm > 0)
        functional.reset_net(model)
        with torch.no_grad():
            model.eval()
            dense = model(x, 0)
            functional.reset_net(model)
            model.set_gains(*router.route(0), hard=True)
            sparse = model(x, 0, hard=True)
            self.assertTrue(torch.equal(dense, sparse))
            self.assertGreater(float(sparse.std()), 0)

    def test_metrics_follow_columns(self):
        m = continual_metrics([[0.8], [0.9, 0.7], [0.5, 0.6, 0.4]])
        self.assertAlmostEqual(m["aac"], 50)
        self.assertAlmostEqual(m["bwt"], -20)
        self.assertAlmostEqual(m["forgetting"], 25)
        self.assertEqual(m["final_acc_per_task"], [50, 60, 40])

    def test_rank_and_gradient(self):
        x = torch.tensor([[0.2, 0.7, 0.4], [0.5, 0.2, 0.1]], requires_grad=True)
        mask = torch.tensor([[True, False, True], [True, True, True]])
        v = select(x, mask, torch.tensor([1, 0]), 0.1)
        self.assertEqual(v.tolist(), [[0.0, 0.0, 1.0], [0.0, 0.0, 0.0]])
        v.sum().backward()
        self.assertGreater(x.grad[0, 2], 0)
        self.assertEqual(x.grad[0, 1], 0)
        self.assertEqual(margin(x, mask, v.bool(), 0.1), 0)
        self.assertGreater(margin(-x, mask, v.bool(), 0.1), 0)

    def test_training_and_resume(self):
        with temporary_run() as tmp:
            out = Path(tmp) / "test"
            args = [
                "--out-dir",
                str(out),
                "--device",
                "cpu",
                "--workers",
                "0",
                "--fake-data",
                "--nodes",
                "4",
                "--p",
                "1",
                "--dim",
                "24",
                "--hidden",
                "12",
                "--epochs",
                "1",
                "--train-limit",
                "16",
                "--test-limit",
                "4",
                "--probe",
                "8",
                "--batch-size",
                "8",
                "--T",
                "2",
            ]
            first = Experiment(config(args + ["--tasks", "1"]))
            first.run()
            second = Experiment(config(args + ["--tasks", "2", "--resume", str(out / "checkpoint.pt")]))
            second.run()
            for a, b in zip(first.net.masked_modules, second.net.masked_modules):
                for p, q in [
                    (a.conv.weight, b.conv.weight),
                    (a.bn.running_mean, b.bn.running_mean),
                    (a.bn.running_var, b.bn.running_var),
                    (a.bn.bias, b.bn.bias),
                    (a.bn.weight, b.bn.weight),
                ]:
                    self.assertTrue(torch.equal(p[a.used], q[a.used]))
            r = second.router
            self.assertTrue(torch.equal(r.task[0], first.router.task[0]))
            self.assertTrue(torch.equal(second.net.readout.weight[0], first.net.readout.weight[0]))
            before = r.route(0)
            r.target_c.logical_not_()
            r.target_e.logical_not_()
            for u, v in zip(before, r.route(0)):
                self.assertTrue(torch.equal(u, v))
            last = second.result["records"][-1]
            self.assertAlmostEqual(second.result["aac"], 50 * sum(x["acc"] for x in last["eval"]))
            self.assertGreater(last["epochs"][0]["seconds"], 0)
            (out / "results.json").unlink()
            restored = Experiment(
                config(args + ["--tasks", "2", "--resume", str(out / "checkpoint.pt"), "--no-progress"])
            )
            restored.run()
            self.assertTrue((out / "results.json").is_file())
            self.assertTrue(all(v["energy"]["nonbinary"] == 0 for v in last["eval"]))
            self.assertTrue(last["full"][0]["connections"] >= last["eval"][0]["energy"]["connections"])
            self.assertFalse(any(collect(Path(tmp), "main", False).values()))

    def test_budget(self):
        with temporary_run() as tmp:
            e = Experiment(
                config(["--smoke", "--fake-data", "--workers", "0", "--out-dir", tmp, "--steps", "5"])
            )
            r = e.router
            r.owner[:, :16] = 0
            r.allocate(1, torch.tensor([0.1]))
            n = r.budget[1, 0].clone()
            r.allocate(1, torch.tensor([0.9]))
            self.assertTrue((r.budget[1, 0] < n).all())
            self.assertTrue((r.budget[1].sum(0) == 16).all())


if __name__ == "__main__":
    unittest.main()
