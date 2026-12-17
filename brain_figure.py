"""An original cutaway diagram. Coordinates are schematic, not an anatomical atlas."""

import re
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.path import Path
from matplotlib.patches import PathPatch, Circle, FancyBboxPatch, FancyArrowPatch, Wedge

INK = "#20394B"
GREY = "#526C7B"
BLUE = "#326FA7"
TEAL = "#0A8075"
GOLD = "#C76631"
VIOLET = "#745397"


def brain_figure(run, task):
    rec = run["records"][task - 1]
    graph = run["graph"]
    d = run["config"]["dim"]
    n = len(graph["preds"])
    live = rec["alive"]
    selected = set(rec["edges"])
    fig = plt.figure(figsize=(14.52, 7.7))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, 1320), ylim=(700, 0), aspect="equal")
    ax.axis("off")

    def text(x, y, s, size=11, c=INK, bold=False, align="center", **kw):
        return ax.text(
            x,
            y,
            s,
            ha=align,
            va="center",
            fontsize=size,
            color=c,
            fontweight="bold" if bold else "normal",
            zorder=14,
            **kw,
        )

    def curve(s, fill="none", edge="#8FAFBD", lw=1, z=1, **kw):
        codes = []
        pts = []
        for cmd, args in re.findall(r"([MLCZ])([^MLCZ]*)", s):
            a = list(map(float, args.split()))
            v = list(zip(a[::2], a[1::2]))
            if cmd == "Z":
                v = [pts[0]]
            pts.extend(v)
            codes.extend(
                [dict(M=Path.MOVETO, L=Path.LINETO, C=Path.CURVE4, Z=Path.CLOSEPOLY)[cmd]]
                * len(v)
            )
        p = PathPatch(
            Path(pts, codes),
            facecolor=fill,
            edgecolor=edge,
            lw=lw,
            zorder=z,
            capstyle="round",
            joinstyle="round",
            **kw,
        )
        ax.add_patch(p)
        return p

    def line(xs, ys, c=GREY, lw=1, z=7, ls="-"):
        ax.plot(xs, ys, color=c, lw=lw, zorder=z, ls=ls, solid_capstyle="round")

    def arrow(a, b, c=INK, rad=0, lw=1.5, ls="-", shrink=0, z=8):
        ax.add_patch(
            FancyArrowPatch(
                a,
                b,
                arrowstyle="-|>",
                mutation_scale=9 + lw * 2,
                connectionstyle=f"arc3,rad={rad}",
                color=c,
                lw=lw,
                linestyle=ls,
                shrinkA=shrink,
                shrinkB=shrink,
                zorder=z,
            )
        )

    def box(x, y, w, h, fc, ec, rad=7):
        ax.add_patch(
            FancyBboxPatch(
                (x, y), w, h, boxstyle=f"round,pad=0,rounding_size={rad}", fc=fc, ec=ec, lw=1.1, zorder=9
            )
        )

    def spike(x, y, w, h, c):
        xs = [0]
        ys = [0]
        for t in [0.13, 0.26, 0.54, 0.79, 0.87]:
            xs.extend([t - 0.018, t, t + 0.018])
            ys.extend([0, -1, 0])
        line(x + np.array(xs + [1]) * w, y + np.array(ys + [0]) * h, c, 1.35, 12)

    def mirror_path(s):
        return re.sub(
            r"([MLCZ])([^MLCZ]*)",
            lambda m: m.group(1)
            + " ".join(
                f"{1200 - float(v):g}" if i % 2 == 0 else f"{float(v):g}"
                for i, v in enumerate(m.group(2).split())
            ),
            s,
        )

    def brain_x(x):
        return x + 175

    def brain_curve(s, *args, **kwargs):
        return curve(
            re.sub(
                r"([MLCZ])([^MLCZ]*)",
                lambda m: m.group(1)
                + " ".join(
                    f"{brain_x(float(v)):g}" if i % 2 == 0 else f"{float(v):g}"
                    for i, v in enumerate(m.group(2).split())
                ),
                s,
            ),
            *args,
            **kwargs,
        )

    # Cerebellar folia, brainstem, cortex and sulci in a medial schematic view.
    brain_curve(
        mirror_path("M476 372 C520 407 527 430 523 480 L582 480 C564 439 579 394 625 354 Z"),
        "#E4EFF0",
        "#91B3B7",
        1.25,
    )
    brain_curve(
        mirror_path("M318 359 C244 388 291 462 349 456 C380 483 473 461 490 410 C494 377 394 343 318 359 Z"),
        "#E0EBF3",
        "#96ADBD",
        1.4,
    )
    for i in range(8):
        x = 299 + i * 5
        y = 392 + i * 8
        brain_curve(mirror_path(f"M{x} {y} C{x+47} {y+10} {447-i*3} {y-25} {475-i*4} {y-8}"), edge="#aac1d0", lw=0.95)
    outline = (
        "M231 296 C201 270 213 222 243 202 C236 172 270 145 300 140 "
        "C307 113 346 100 370 101 C389 73 428 65 461 72 C484 48 529 46 554 57 "
        "C590 39 631 45 651 58 C688 48 731 63 746 83 C786 74 819 94 833 116 "
        "C873 111 906 137 914 157 C952 162 979 197 976 223 C1014 246 1008 288 986 308 "
        "C1002 343 966 369 936 371 C930 395 875 406 842 383 C808 419 768 424 739 418 "
        "C720 442 674 450 648 432 C614 444 578 414 560 390 C499 362 457 370 423 380 "
        "C379 403 342 386 317 372 C279 382 242 356 247 332 C226 327 219 313 231 296 Z"
    )
    outline = mirror_path(outline)
    outline = re.sub(
        r"([MLCZ])([^MLCZ]*)",
        lambda m: m.group(1)
        + " ".join(
            f"{brain_x(float(v)):g}" if i % 2 == 0 else f"{float(v):g}"
            for i, v in enumerate(m.group(2).split())
        ),
        outline,
    )
    brain = curve(outline, "#EDF5F9", "#7D9DAF", 1.6, 2)

    def inside(path, fc, ec="none", width=0.9, z=3):
        p = brain_curve(mirror_path(path), fc, ec, width, z)
        p.set_clip_path(brain)

    inside("M173 137 L427 45 C386 152 491 212 407 306 L214 392 Z", "#DFEDF8")
    inside("M564 27 C556 109 650 153 614 231 C586 282 705 269 767 266 L890 76 Z", "#DDEFEF")
    inside("M438 363 C527 273 695 317 805 272 C856 268 880 356 814 438 L621 459 Z", "#E0EFE8")
    inside(
        "M814 102 C895 171 820 197 840 249 C869 322 812 329 842 385 L990 422 L1030 113 Z",
        "#F9E4D6",
        "#DFC3AC",
        1.1,
    )
    folds = [
        "M242 201 C259 194 284 205 291 182 C300 158 339 173 347 145",
        "M231 295 C269 273 218 231 275 222 C295 219 302 194 331 201",
        "M246 331 C282 322 274 291 312 299 C356 311 372 270 396 289",
        "M314 371 C337 327 307 328 364 328 C404 329 390 302 422 303",
        "M369 101 C368 140 411 100 432 132 C447 157 470 110 503 139",
        "M457 72 C465 99 507 76 521 107 C531 130 558 112 571 146",
        "M554 57 C546 101 597 67 608 91 C624 127 644 89 668 136",
        "M650 58 C648 98 698 79 706 114 C713 146 753 100 765 142",
        "M745 83 C764 115 810 120 802 159 C798 188 827 174 825 205",
        "M833 116 C826 154 888 151 882 180 C871 208 918 179 920 205",
        "M914 157 C909 179 959 187 945 216 C933 236 971 238 976 222",
        "M986 308 C969 284 948 323 923 300 C899 278 886 314 864 311",
        "M936 371 C916 349 874 377 873 345 C872 327 904 349 918 327 C931 311 963 339 973 322",
        "M842 384 C821 361 845 341 813 325 C781 310 756 345 743 323",
        "M739 418 C749 400 778 414 786 383 C793 354 826 393 828 354",
        "M647 432 C664 407 700 432 713 397 C722 368 753 396 764 357",
        "M402 382 C425 367 399 349 443 345 C466 342 467 319 494 327",
        "M335 248 C386 229 352 190 400 185 C454 179 434 229 480 210",
        "M534 242 C538 193 506 178 539 156 C563 142 590 184 603 159",
        "M671 274 C714 241 681 223 721 202 C760 189 743 166 766 159",
    ]
    for s in folds:
        inside(s, "none", "#ffffff", 4.4, 4)
        inside(s, "none", "#aac1cd", 0.85, 4)
    inside(
        "M384 327 C433 225 547 262 630 274 C702 285 759 262 795 300 C762 296 700 328 603 310 C504 297 450 294 384 327 Z",
        "#fcfefd",
        "#a0baca",
        1.1,
        5,
    )
    curve(outline, edge="#7895A8", lw=1.35, z=6)
    text(18, 23, "a", 16, INK, True)
    text(40, 23, "Brain-inspired routing", 13, INK, True, "left")
    text(781, 20, "Cortical graph", 13, BLUE, True)
    line([781, 781], [34, 56], BLUE, 1)

    # Order is identical to the model's flattened incoming edges, then readout edges.
    xy = [
        (285, 239),
        (325, 166),
        (345, 265),
        (382, 121),
        (411, 206),
        (435, 268),
        (468, 104),
        (474, 172),
        (527, 123),
        (524, 224),
        (576, 177),
        (495, 262),
        (586, 249),
        (547, 84),
        (600, 101),
        (644, 210),
        (645, 145),
        (704, 186),
        (693, 112),
        (744, 145),
        (650, 253),
        (727, 236),
        (780, 178),
        (770, 270),
        (625, 73),
        (745, 102),
        (795, 221),
        (830, 164),
        (810, 301),
        (829, 249),
    ]
    if n != 30:
        xy = (
            [(310 + 490 * (i % 6) / 5, 165 + 51 * (i // 6)) for i in range(n)]
            if n < 18
            else [(336 + 470 * i / (n - 1), 188 + 68 * np.sin(i * 2.4)) for i in range(n)]
        )
    xy = [(brain_x(1200 - x), y) for x, y in xy]
    pairs = [(j, i) for i, parents in enumerate(graph["preds"]) for j in parents]
    for k, (a, b) in enumerate(pairs):
        if k not in selected:
            line(*zip(xy[a], xy[b]), "#9eb6c5", 0.48, 5)
    for k, (a, b) in enumerate(pairs):
        if k in selected:
            arrow(xy[a], xy[b], BLUE, 0.09 * (-1) ** k, 1.25, shrink=7)
    for k, i in enumerate(graph["sinks"], len(pairs)):
        if k in selected:
            arrow(xy[i], (470, 282), GOLD, 0.08, 1.8, shrink=7)
    for i, (x, y) in enumerate(xy):

        def count(key):
            return sum((3 + 2 * i) * d <= j < (5 + 2 * i) * d for j in rec[key])

        frac = count("fresh") / max(1, count("channels"))
        ax.add_patch(Circle((x, y), 10.4, fc="white", ec="none", zorder=9))
        ax.add_patch(Circle((x, y), 8.4, fc=BLUE if live[i] else "#ccd7de", ec="none", zorder=10))
        if frac:
            ax.add_patch(Wedge((x, y), 8.4, 90, 90 + 360 * frac, fc=GOLD, ec="none", zorder=11))

    # Feedforward and modulating signals use different visual channels.
    text(22, 236, "Image input", 12, INK, True, "left")
    # Side-view eyeball, with cornea and pupil facing the incoming image.
    ax.add_patch(Circle((222, 302), 57, fc="#e7eff0", ec="#8099a0", lw=1.15, zorder=0))
    ax.add_patch(Circle((222, 302), 49, fc="#fffefb", ec="#c1d0d1", lw=0.8, zorder=1))
    curve(
        "M169 278 C153 286 151 318 169 326 C177 321 181 313 181 302 C181 291 177 283 169 278 Z",
        "#d9e9eb",
        "#718e97",
        1.0,
        2,
    )
    ax.add_patch(Circle((183, 302), 23, fc="#688d9a", ec="#496e7b", lw=0.9, zorder=3))
    ax.add_patch(Circle((177, 302), 12, fc="#20394b", ec="#172d3b", lw=0.6, zorder=4))
    ax.add_patch(Circle((184, 294), 5, fc="white", ec="none", alpha=0.88, zorder=5))
    curve("M260 265 C272 283 272 320 260 339", edge="#9eb3b8", lw=1.0, z=2)
    curve("M275 287 C294 291 302 296 312 302 C302 308 294 313 275 317 Z", "#d5e2e5", "#8099a0", 0.8, 0)
    for j, c in enumerate([BLUE, TEAL, GOLD]):
        x = 34 + 16 * j
        y = 271 + 4 * j
        box(x, y, 54, 34, "white", c, 2)
        curve(
            f"M{x+3} {y+30} L{x+18} {y+12} L{x+28} {y+23} L{x+38} {y+15} L{x+51} {y+30} Z",
            c,
            "none",
            0,
            10,
        )
        ax.add_patch(Circle((x + 30, y + 8), 3, fc=c, zorder=11))
    arrow((121, 302), (157, 302), TEAL, lw=1.8, z=12)
    curve("M312 302 C365 306 420 425 810 425 L868 425 L868 400", edge=TEAL, lw=2, z=8)
    arrow((868, 418), (868, 400), TEAL, lw=2)
    box(670, 316, 265, 84, "#fffefa", "#88a3ad", 28)
    line([802, 802], [327, 389], "#c4cfd3", 1, 11)
    text(736, 342, "DAG-GRU", 12, VIOLET, True)
    text(736, 355, "Task ID + reuse budget", 8.6, GREY)
    text(736, 378, "Binary gates", 9, GREY)
    text(868, 347, "Stem", 12, TEAL, True)
    text(868, 370, "+ input node", 10, GREY)
    sources = [i for i,parents in enumerate(graph['preds']) if not parents and live[i]]
    for i in sources:
        arrow((brain_x(680), 324), xy[i], TEAL, -.12 if xy[i][0] > 875 else .08, 1.2, shrink=8)
    target = min((i for i in range(n) if live[i]), key=lambda i: (xy[i][0] - brain_x(714)) ** 2 + (xy[i][1] - 272) ** 2)
    arrow((736, 325), xy[target], VIOLET, -.18, 1.7, "--", shrink=8)
    box(415, 252, 110, 61, "#fffaf6", "#d78c61", 13)
    text(470, 270, "Task", 11, GOLD, True)
    text(470, 292, "head", 11, GOLD, True)
    text(280, 210, "Prefrontal cortex", 9.8, "#d78c61", True)
    line([355, 355, 415], [220, 235, 252], "#d78c61", 1.0)
    text(1190, 425, "Thalamus", 9.8, "#88a3ad", True, "left")
    line([935, 1152, 1184], [400, 400, 420], "#88a3ad", 1.0, z=10)
    for x, c, s in [(35, GOLD, "New"), (145, BLUE, "Reused"), (280, "#ccd7de", "Inactive")]:
        ax.add_patch(Circle((x, 505), 6.5, color=c))
        text(x + 14, 505, s, 10, INK, False, "left")
    for x, c, ls, label in [
        (420, BLUE, "-", "Active edge"),
        (612, TEAL, "-", "Spike flow"),
        (804, VIOLET, "--", "Routing control"),
    ]:
        arrow((x, 505), (x + 34, 505), c, lw=1.6, ls=ls)
        text(x + 42, 505, label, 10, INK, False, "left")
    line([18, 1182], [531, 531], "#bdcdd5", 0.85)
    text(18, 557, "b", 16, INK, True)
    text(40, 557, "Inside a cortical node", 13, INK, True, "left")
    for j in range(3):
        spike(31, 597 + 24 * j, 73, 14, TEAL)
        arrow((109, 591 + 24 * j), (147, 615), TEAL, lw=1.1)
    for x in (167, 1008):
        ax.add_patch(Circle((x, 615), 20, fc="#e3f3ee", ec=TEAL, lw=1.2, zorder=9))
        text(x, 615, "OR", 10, TEAL, True)
    for x in (223, 624):
        box(x, 590, 319, 50, "#f1f6fa", "#95b3ca")
        for dx, label in [(38, "Conv"), (111, "BN"), (180, "LIF"), (266, "Mask")]:
            text(x + dx, 615, label, 11, VIOLET if dx == 266 else INK, True)
        for start, end in [(62, 86), (129, 156), (200, 232)]:
            arrow((x + start, 615), (x + end, 615), GREY, lw=1, z=11)
    for x, u in [(188, 222), (543, 623), (944, 987), (1029, 1070)]:
        arrow((x, 615), (u, 615), TEAL, lw=1.65)
    line([580, 580, 1008], [615, 568, 568], TEAL, 1.35)
    arrow((1008, 568), (1008, 594), TEAL, lw=1.35)
    text(795, 553, "Binary skip connection", 10, TEAL)
    spike(1075, 626, 94, 23, TEAL)
    for x, s in [
        (107, "Selected inputs"),
        (382, "First spiking layer"),
        (784, "Second spiking layer"),
        (1090, "Output spikes"),
    ]:
        text(x, 668, s, 10, GREY)
    return fig
