"""Generate the two experiment tables and four report figures from local JSON."""

import argparse
import csv
import json
from dagsnn.metrics import continual_metrics
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Wedge, Patch, FancyBboxPatch
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import PercentFormatter, MaxNLocator
import networkx as nx
import numpy as np
from scipy.stats import spearmanr

# Han et al., ADR-SNN, arXiv:2309.09550v4, Tables 1 and 2. No reproduced baselines.
ACCURACY = [
    ["EWC", "45.89 ± 0.96", "61.11 ± 1.43", "50.04 ± 4.26"],
    ["SI", "66.92 ± 0.17", "64.81 ± 1.00", "61.10 ± 0.82"],
    ["MAS", "61.88 ± 0.27", "64.77 ± 0.78", "60.40 ± 1.74"],
    ["HNET", "48.69 ± 0.37", "63.57 ± 1.03", "70.48 ± 0.25"],
    ["LSTM NET", "60.11 ± 0.88", "66.61 ± 3.77", "79.96 ± 0.26"],
    ["DSD-SNN", "64.44 ± 0.24", "77.92 ± 0.29", "81.17 ± 0.73"],
    ["ADR-SNN", "73.48 ± 0.46", "80.12 ± 0.25", "86.65 ± 0.20"],
]
ENERGY = [
    ("EWC SNN", 11.2, 3840, 11.1, 4),
    ("MAC SNN", 11.2, 3840, 11.1, 4),
    ("PODNet DNN", 11.2, 3840, 11.1, 5.1),
    ("iCaRL DNN", 11.2, 3840, 11.1, 5.1),
    ("DER++ DNN", 11.2, 3840, 11.1, 5.1),
    ("DSD-SNN", 115.8, 5362, 38.4, 13.8),
    ("DER DNN", 61.6, 21472, 61.1, 28.1),
    ("SCA-SNN", 8.4, 3111, 9.2, 3.3),
    ("ADR-SNN", 1.6, 1572, 1.5, 1.1),
]
BLUE, ORANGE, TEAL, GRAY = "#346CA6", "#DC7949", "#188477", "#D6DDE2"
INK, MUTED = "#203040", "#526577"
OCEAN = LinearSegmentedColormap.from_list(
    "ocean", ["#f1f7fa", "#c8e3ed", "#7cb6d2", "#397ba8", "#17436e"]
)
JADE = LinearSegmentedColormap.from_list("jade", ["#f1f8f6", "#bce3d8", "#70beb1", "#21877e", "#0b504f"])
plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans"],
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "mathtext.fontset": "stixsans",
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.labelsize": 10,
        "axes.edgecolor": "#91a1ac",
        "axes.linewidth": 0.7,
        "text.color": INK,
        "axes.labelcolor": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "xtick.major.size": 3,
        "ytick.major.size": 3,
        "legend.frameon": False,
        "legend.fontsize": 9,
        "axes.axisbelow": True,
        "grid.color": "#e2e8eb",
        "grid.linewidth": 0.65,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titleweight": "bold",
        "axes.titlepad": 10,
        "svg.fonttype": "none",
    }
)


def validate(run):
    n = run["config"]["steps"]
    rows = run["acc_matrix"]
    if len(rows) != n:
        raise ValueError("Incomplete accuracy matrix")
    for i, (row, rec) in enumerate(zip(rows, run["records"])):
        if len(rec["eval"]) != i + 1 or len(rec["similarity"]) != i:
            raise ValueError(f"Incomplete evaluation or similarity at stage {i+1}")
        if len(rec["epochs"]) != run["config"]["epochs"] or len(rec["alive"]) != run["config"]["nodes"]:
            raise ValueError(f"Incomplete training or graph at stage {i+1}")
        if (
            len(rec["channels"]) != rec["new_channels"] + rec["reused_channels"]
            or len(rec["fresh"]) != rec["new_channels"]
        ):
            raise ValueError(f"Channel count mismatch at stage {i+1}")
        for j, v in enumerate(rec["eval"]):
            if v["acc"] != row[j] or not all(
                0 <= v[key] <= 1 for key in ("acc", "channels_iou", "edges_iou")
            ):
                raise ValueError(f"Invalid accuracy or route stability at stage {i+1}")
    run.update(continual_metrics(rows))
    if n == 10:
        last = run["records"][-1]
        if len(last.get("full", [])) != n:
            raise ValueError("Missing full-network reference")
        for e in last["full"] + [v["energy"] for v in last["eval"]]:
            if not e or e["nonbinary"] != 0 or len(e["node_fr"]) != run["config"]["nodes"]:
                raise ValueError("Missing or invalid spike statistics")
            for key in ("adr_mj", "event_mj", "connections", "neurons", "flops", "mac", "ac"):
                if not np.isfinite(e[key]) or e[key] < 0:
                    raise ValueError(f"Invalid energy field {key}")


def collect(root, tag, preview):
    groups = {5: [], 10: [], 20: []}
    settings = None
    for path in sorted(root.glob("*/results.json")):
        run = json.loads(path.read_text(encoding="utf8"))
        if run.get("version") != 2:
            continue
        c = run["config"]
        check = any(c[k] for k in ["smoke", "fake_data", "train_limit", "test_limit"])
        if c["tag"] != tag or check != preview or len(run["records"]) != c["steps"]:
            continue
        try:
            validate(run)
        except (ValueError, KeyError, TypeError, IndexError) as exc:
            raise ValueError(f"Cannot report {path}: {exc}") from exc
        ignore = {
            "tasks",
            "steps",
            "seed",
            "workers",
            "device",
            "out_dir",
            "data_root",
            "resume",
            "eval_batch_size",
            "no_progress",
        }
        signature = {k: v for k, v in c.items() if k not in ignore}
        if settings is not None and signature != settings:
            raise ValueError(f"Inconsistent settings for tag {tag}: {path}")
        settings = signature
        bucket = groups[c["steps"]]
        if any(x["config"]["seed"] == c["seed"] for x in bucket):
            raise ValueError(f"Duplicate seed: {path}")
        bucket.append(run)
    return groups


def save(fig, out, name, preview):
    if preview:
        fig.suptitle("PIPELINE CHECK ONLY   /   NOT EXPERIMENTAL RESULTS", color="#b23d23", fontsize=10)
    for ext in ("png", "svg", "pdf"):
        fig.savefig(
            out / f"{name}.{ext}", dpi=400, bbox_inches="tight", pad_inches=0.09, facecolor="white"
        )
    plt.close(fig)


def summary(values):
    if not values:
        return "N/A"
    return (
        f"{np.mean(values):.4g}"
        if len(values) == 1
        else f"{np.mean(values):.4g} ± {np.std(values,ddof=1):.3g}"
    )


def tables(groups, out, preview):
    a = [["Method", "5 steps (%)", "10 steps (%)", "20 steps (%)", "Source"]]
    a += [row + ["ADR-SNN Tab. 1"] for row in ACCURACY]
    a.append(
        ["DAG-SNN"]
        + [
            f"{runs[0]['aac']:.2f}" if len(runs) == 1 else summary([r["aac"] for r in runs])
            for runs in groups.values()
        ]
        + ["Local"]
    )
    b = [["Method", "Conn. (M)", "Neurons*", "Ops (1e8)", "Energy* (mJ)", "Event (mJ)", "Source"]]
    b += [[*row, "N/A", "ADR-SNN Tab. 2"] for row in ENERGY]
    for full in [False, True]:
        values = []
        for r in groups[10]:
            last = r["records"][-1]
            samples = last["full"] if full else [x["energy"] for x in last["eval"]]
            values.append(
                np.mean(
                    [
                        [
                            x["connections"] / 1e6,
                            x["neurons"],
                            x["flops"] / 1e8,
                            x["adr_mj"],
                            x["event_mj"],
                        ]
                        for x in samples
                    ],
                    axis=0,
                )
            )
        b.append(
            ["DAG-SNN full" if full else "DAG-SNN"]
            + [summary([v[i] for v in values]) for i in range(5)]
            + ["Reference" if full else "Local"]
        )
    seeds = "; ".join(f"{s} steps: {[r['config']['seed'] for r in runs]}" for s, runs in groups.items())
    for name, rows in [("table1", a), ("table2", b)]:
        note = "Han et al., ADR-SNN (arXiv:2309.09550v4), quoted, not reproduced. Local seeds: " + seeds
        if name == "table2":
            note += "\n* Published neurons/energy vs local active channels/Eq.2 estimate. Full = cost reference only. Not hardware measurements."
        if preview:
            note = "CHECK ONLY. " + note
        with (out / f"{name}.csv").open("w", encoding="utf-8-sig", newline="") as f:
            csv.writer(f).writerows(rows)
        lines = ["| " + " | ".join(map(str, row)) + " |" for row in rows]
        lines.insert(1, "|" + "---|" * len(rows[0]))
        (out / f"{name}.md").write_text("\n".join(lines) + "\n\n" + note, encoding="utf8")
        second = name == "table2"
        fig, ax = plt.subplots(figsize=(11.4 if second else 9, 0.31 * len(rows) + 0.87))
        fig.subplots_adjust(left=0.01, right=0.99, top=0.98, bottom=0.02)
        ax.axis("off")
        ax.set(xlim=(0, 1), ylim=(len(rows) + 2.4, -0.1))
        xs = (
            [0.01, 0.285, 0.412, 0.544, 0.699, 0.837, 0.985]
            if second
            else [0.01, 0.337, 0.555, 0.77, 0.985]
        )
        split = len(rows) - (2 if second else 1)
        ax.axhspan(split, split + 1, color="#e7f3f1", lw=0)
        for y, lw in [(0, 1.3), (1, 0.75), (split, 0.75), (len(rows), 1.3)]:
            ax.axhline(y, color=INK, lw=lw)
        for i, row in enumerate(rows):
            for j, (x, v) in enumerate(zip(xs, row)):
                ax.text(
                    x,
                    i + 0.5,
                    str(v),
                    ha="right" if j else "left",
                    va="center",
                    fontsize=9.6,
                    weight="bold" if i in (0, split) else "normal",
                    color="#0e615c" if i == split else INK,
                )
        ax.text(0.01, len(rows) + 0.35, note, fontsize=8.5, va="top", color=MUTED, linespacing=1.5)
        save(fig, out, name, preview)


def panel(ax, letter, title):
    ax.set_title(f"({letter})   {title}", loc="left", pad=12)


def architecture(out, preview):
    fig, ax = plt.subplots(figsize=(11.5, 4.1))
    fig.subplots_adjust(left=0.01, right=0.99, top=0.96, bottom=0.02)
    ax.set(xlim=(0, 12), ylim=(0, 4.1))
    ax.axis("off")

    def box(x, y, label, c):
        ax.add_patch(
            FancyBboxPatch(
                (x - 0.98, y - 0.33),
                1.96,
                0.66,
                boxstyle="round,pad=.02,rounding_size=.065",
                facecolor=c + "10",
                edgecolor=c,
                lw=1.1,
            )
        )
        ax.text(
            x,
            y,
            label,
            ha="center",
            va="center",
            weight="bold",
            fontsize=10,
            color=INK,
            linespacing=1.27,
        )

    def arrow(x, y, u, v, c=MUTED, dashed=False):
        ax.annotate(
            "",
            (u, v),
            (x, y),
            arrowprops=dict(
                arrowstyle="-|>",
                mutation_scale=12,
                lw=1.1,
                color=c,
                linestyle="--" if dashed else "-",
                shrinkA=1,
                shrinkB=1,
            ),
        )

    xx = np.linspace(1.12, 10.88, 5)
    for row, (y, color, names) in enumerate(
        [
            (
                3.45,
                ORANGE,
                [
                    "Training probes",
                    "Prototype\nsimilarity",
                    "New / reuse\nbudgets",
                    "Routing margin",
                    "Past masks",
                ],
            ),
            (2.05, BLUE, ["Task embedding", "DAG-GRU", "Group Top-K\n+ STE", "Binary masks", None]),
            (
                0.65,
                TEAL,
                ["Input image", "Spiking stem", "Input node", "Routed DAG\nOR aggregation", "Task head"],
            ),
        ]
    ):
        for i, label in enumerate(names):
            if label:
                box(xx[i], y, label, color)
        for i in range([2, 3, 4][row]):
            arrow(xx[i] + 1, y, xx[i + 1] - 1, y)
    arrow(xx[4] - 1, 3.45, xx[3] + 1, 3.45, ORANGE, True)
    arrow(xx[2], 3.1, xx[2], 2.40, ORANGE)
    arrow(xx[3], 1.70, xx[3], 1, BLUE)
    ax.plot([xx[1], xx[1], xx[3], xx[3]], [2.4, 2.77, 2.77, 2.77], ls="--", lw=1, color=ORANGE)
    arrow(xx[3], 2.77, xx[3], 3.1, ORANGE, True)
    ax.text(xx[1] - 0.1, 2.76, "Prior-task scores", va="center", ha="right", color=MUTED, fontsize=9)
    ax.text(
        xx[4],
        2.05,
        "Freeze active channels\nand BN after each task",
        color=MUTED,
        ha="center",
        va="center",
        fontsize=9.5,
    )
    ax.text(xx[3] + 0.13, 1.35, "Edges and channels", va="center", fontsize=9, color=BLUE)
    ax.text(
        xx[1], 1.35, "Conv  /  BN  /  LIF  /  MaxPool", ha="center", va="center", color=TEAL, fontsize=9
    )
    save(fig, out, "fig1_architecture", preview)


def matrix(ax, values, lo, hi, cmap, fmt, labels):
    n = len(values)
    im = ax.imshow(values, cmap=cmap, vmin=lo, vmax=hi, interpolation="nearest")
    for i, j in zip(*np.where(np.isfinite(values))):
        v = values[i, j]
        ax.text(
            j,
            i,
            format(v, fmt),
            fontsize=8.1,
            ha="center",
            va="center",
            color="white" if im.norm(v) > 0.64 else INK,
        )
    ax.set(
        xticks=range(n),
        yticks=range(n),
        xticklabels=range(1, n + 1),
        yticklabels=range(1, n + 1),
        xlabel=labels[0],
        ylabel=labels[1],
    )
    ax.set_xticks(np.arange(0.5, n - 1), minor=True)
    ax.set_yticks(np.arange(0.5, n - 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=1)
    ax.tick_params(which="both", length=0)
    ax.spines[:].set_visible(False)
    cb = ax.figure.colorbar(im, ax=ax, shrink=0.79, fraction=0.04, pad=0.045, aspect=27)
    cb.outline.set_visible(False)
    cb.locator = MaxNLocator(5)
    cb.update_ticks()


def stability(groups, records, out, preview):
    fig, axes = plt.subplots(2, 2, figsize=(10.2, 9), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.13, h_pad=0.14, hspace=0.06, wspace=0.04)
    ax = axes[0, 0]
    panel(ax, "a", "Average accuracy")
    ax.grid(axis="y")
    for (s, runs), color, marker in zip(groups.items(), [BLUE, TEAL, ORANGE], ["o", "s", "^"]):
        if not runs:
            continue
        y = np.mean([[100 * np.mean(row) for row in r["acc_matrix"]] for r in runs], 0)
        x = np.arange(1, s + 1) / s
        ax.plot(
            x, y, marker=marker, color=color, lw=1.8, ms=5.1, mec="white", mew=0.7, label=f"{s} tasks"
        )
        ax.text(1.024, y[-1], f"{y[-1]:.2f}", color=color, fontsize=9, va="center", weight="bold")
    ax.set(
        xlim=(0, 1.18),
        xticks=np.arange(0, 1.1, 0.2),
        xlabel="Tasks completed",
        ylabel="Mean accuracy (%)",
    )
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.margins(y=0.16)
    ax.legend(loc="best", ncols=3, handlelength=1.6, columnspacing=1.2)
    for ax, letter, key, title in zip(
        axes.flat[1:],
        "bcd",
        ["acc", "channels_iou", "edges_iou"],
        ["Test accuracy (%)", "Channel stability (Jaccard)", "Edge stability (Jaccard)"],
    ):
        panel(ax, letter, title)
        mat = np.full((len(records), len(records)), np.nan)
        for j, rec in enumerate(records):
            mat[: j + 1, j] = [v[key] for v in rec["eval"]]
        if key == "acc":
            mat *= 100
            matrix(
                ax,
                mat,
                5 * np.floor(np.nanmin(mat) / 5),
                5 * np.ceil(np.nanmax(mat) / 5) + 0.001,
                OCEAN,
                ".1f",
                ("After task", "Test task"),
            )
        else:
            low = min(
                v[k] for rec in records for v in rec["eval"] for k in ["edges_iou", "channels_iou"]
            )
            matrix(
                ax, mat, min(0.9, np.floor(low * 10) / 10), 1, JADE, ".2f", ("After task", "Test task")
            )
    save(fig, out, "fig2_stability", preview)


def pathway(ax, run, t, letter):
    rec = run["records"][t]
    d = run["config"]["dim"]
    preds = run["graph"]["preds"]
    g = nx.DiGraph()
    g.add_nodes_from(range(len(preds)))
    pairs = [(j, i) for i, parents in enumerate(preds) for j in parents]
    g.add_edges_from(pairs)
    levels = list(nx.topological_generations(g))
    pos = {}
    for k, level in enumerate(levels):
        for j, i in enumerate(level):
            pos[i] = (
                k / max(1, len(levels) - 1),
                0.7 * ((j + 0.5) / len(level) - 0.5) + 0.025 * (-1) ** k,
            )
    active = [e for j, e in enumerate(pairs) if j in rec["edges"]]
    for edges, color, lw in [(pairs, "#e4e9ec", 0.5), (active, "#547b9c", 1.04)]:
        nx.draw_networkx_edges(
            g,
            pos,
            edgelist=edges,
            ax=ax,
            arrows=True,
            arrowsize=7,
            node_size=150,
            width=lw,
            edge_color=color,
            connectionstyle="arc3,rad=.085",
        )
    for i, p in pos.items():

        def count(key):
            return sum((3 + 2 * i) * d <= j < (5 + 2 * i) * d for j in rec[key])

        n = count("channels")
        frac = count("fresh") / max(1, n)
        for start, end, c in [(0, 360, BLUE if n else GRAY), (0, 360 * frac, ORANGE)]:
            if end:
                ax.add_patch(Wedge(p, 0.033, start, end, fc=c, ec="white", lw=0.55, zorder=4))
    ax.set(xlim=(-0.05, 1.05), ylim=(-0.39, 0.39), aspect="equal")
    ax.axis("off")
    panel(ax, letter, f'Task {t+1}   /   {sum(rec["alive"])} active nodes')


def reuse(r, out, preview):
    records = r["records"]
    n = len(records)
    fig = plt.figure(figsize=(14.5, 8.35), layout="constrained")
    gs = fig.add_gridspec(3, 3, height_ratios=[0.82, 0.095, 1])
    for j, t in enumerate([0, n // 2 - 1, n - 1]):
        pathway(fig.add_subplot(gs[0, j]), r, t, "abc"[j])
    legend = fig.add_subplot(gs[1, :])
    legend.axis("off")
    legend.legend(
        handles=[
            Patch(color=c, label=l)
            for c, l in [(ORANGE, "New channels"), (BLUE, "Reused channels"), (GRAY, "Inactive nodes")]
        ],
        ncols=3,
        loc="center",
    )
    sim = np.full((n, n), np.nan)
    iou = sim.copy()
    for i, rec in enumerate(records):
        sim[i, :i] = rec["similarity"]
        u = set(rec["channels"])
        for j in range(i):
            v = set(records[j]["channels"])
            iou[i, j] = len(u & v) / len(u | v)
    for j, (data, title, cmap) in enumerate(
        [(sim, "Prototype cosine similarity", JADE), (iou, "Channel overlap (Jaccard)", OCEAN)]
    ):
        ax = fig.add_subplot(gs[2, j])
        panel(ax, "de"[j], title)
        lo = np.floor(10 * np.nanmin(data)) / 10
        matrix(
            ax,
            data,
            lo,
            max(lo + 0.1, np.ceil(10 * np.nanmax(data)) / 10),
            cmap,
            ".2f",
            ("Earlier task", "New task"),
        )
    ax = fig.add_subplot(gs[2, 2])
    panel(ax, "f", "Similarity and reuse")
    ax.grid()
    idx = np.tril_indices(n, -1)
    s, y = sim[idx], iou[idx]
    rho = "N/A"
    if np.ptp(s) > 0 and np.ptp(y) > 0:
        rho = f"{spearmanr(s,y)[0]:.3f}"
        grid = np.linspace(s.min(), s.max())
        ax.plot(grid, np.polyval(np.polyfit(s, y, 1), grid), color=ORANGE, lw=1.65)
    ax.scatter(s, y, color=BLUE, s=36, edgecolors="white", linewidth=0.65, alpha=0.86, zorder=3)
    ax.set(xlabel="Prototype cosine similarity", ylabel="Channel overlap (Jaccard)")
    ax.set_title(f"(f)   Similarity and reuse   /   ρ = {rho}", loc="left", fontsize=11)
    save(fig, out, "fig3_reuse", preview)


def efficiency(records, out, preview):
    fig, axes = plt.subplots(
        2, 2, figsize=(11.8, 6.8), layout="constrained", gridspec_kw={"width_ratios": [1.28, 1]}
    )
    fig.get_layout_engine().set(h_pad=0.15, w_pad=0.15, hspace=0.07, wspace=0.05)
    x = np.arange(1, len(records) + 1)
    last = records[-1]
    data = [item["energy"] for item in last["eval"]]
    for ax, letter, title in zip(
        axes.flat,
        "abcd",
        [
            "Channel allocation",
            "Energy per image",
            "Spike rate at node inputs",
            "Dynamic energy by operation",
        ],
    ):
        panel(ax, letter, title)
        ax.grid(axis="y")
        ax.set(xticks=x, xlabel="Task")
    ax = axes[0, 0]
    fresh = [v["new_channels"] for v in records]
    ax.bar(x, fresh, 0.69, color=ORANGE, label="New")
    ax.bar(x, [v["reused_channels"] for v in records], 0.69, bottom=fresh, color=BLUE, label="Reused")
    ax.set_ylabel("Active channels")
    ax.set_ylim(0, ax.get_ylim()[1] * 1.24)
    twin = ax.twinx()
    (line,) = twin.plot(
        x,
        [v["used"] * 100 for v in records],
        "-o",
        color=TEAL,
        mec="white",
        ms=5,
        lw=1.7,
        label="Frozen",
    )
    twin.set(ylim=(0, 130), yticks=range(0, 101, 25), ylabel="Frozen channels (%)")
    twin.tick_params(colors=TEAL)
    ax.legend(handles=[*ax.containers, line], loc="upper left", ncols=3)
    ax = axes[0, 1]
    ax.set_ylabel("Estimated mJ / image")
    ax.bar(
        x - 0.18, [v["event_mj"] for v in last["full"]], 0.36, color="#aebecb", label="Full reference"
    )
    ax.bar(x + 0.18, [v["event_mj"] for v in data], 0.36, color=TEAL, label="Dynamic")
    ax.set_ylim(0, ax.get_ylim()[1] * 1.23)
    ax.legend(loc="upper left", ncols=2)
    ax = axes[1, 0]
    ax.grid(False)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)
    rates = np.array([v["node_fr"] for v in data], float) * 100
    im = ax.imshow(
        rates, aspect="auto", cmap=JADE.with_extremes(bad="#e4e7ea"), vmin=0, interpolation="nearest"
    )
    ticks = [1] + list(range(5, rates.shape[1] + 1, 5))
    ax.set(
        xticks=np.array(ticks) - 1,
        xticklabels=ticks,
        yticks=x - 1,
        yticklabels=x,
        xlabel="Graph node  (gray: inactive)",
        ylabel="Test task",
    )
    cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.035)
    cb.outline.set_visible(False)
    cb.set_label("Spike rate (%)")
    ax = axes[1, 1]
    mac = np.array([v["mac"] * 4.6e-6 for v in data])
    ac = np.array([v["ac"] * 0.9e-6 for v in data])
    ax.bar(x, mac, 0.68, color=BLUE, label="MAC")
    ax.bar(x, ac, 0.68, bottom=mac, color="#56b4a5", label="AC")
    ax.set_ylabel("Estimated µJ / image")
    ax.set_ylim(0, ax.get_ylim()[1] * 1.22)
    ax.legend(ncols=2, loc="upper left")
    save(fig, out, "fig4_energy", preview)


def figures(groups, r, out, preview):
    stability(groups, r["records"], out, preview)
    reuse(r, out, preview)
    efficiency(r["records"], out, preview)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--tag", default="main")
    parser.add_argument("--preview", action="store_true")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--out", type=Path, help="Separate output directory for regenerated figures")
    args = parser.parse_args()
    groups = collect(args.runs, args.tag, args.preview)
    if not any(groups.values()):
        parser.error("No complete matching runs. For smoke checks use --preview.")
    out = args.out or args.runs / ("preview_" + args.tag if args.preview else "report_" + args.tag)
    out.mkdir(exist_ok=True, parents=True)
    tables(groups, out, args.preview)
    if groups[10]:
        run = next(
            (r for r in groups[10] if args.seed is None or r["config"]["seed"] == args.seed), None
        )
        if run is None:
            parser.error("Requested 10-step seed not found")
        print("Mechanism figures: seed", run["config"]["seed"])
        from brain_figure import brain_figure
        save(brain_figure(run,5),out,'fig1_architecture',args.preview)
        figures(groups, run, out, args.preview)
    else:
        architecture(out,args.preview)
        print("10-step run missing: mechanism figures not generated")
    print(out)
