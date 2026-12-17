"""Launch the three splits sequentially, resuming matching checkpoints."""

import argparse
from pathlib import Path
import subprocess
import sys
from train import config


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    args, common = parser.parse_known_args()
    reserved = {
        "--steps",
        "--tasks",
        "--seed",
        "--out-dir",
        "--resume",
        "--fake-data",
        "--test-limit",
        "--train-limit",
    }
    if any(item.split("=")[0] in reserved for item in common):
        parser.error("Use train.py for single runs or limits; use --seeds for multiple seeds")
    root = Path(__file__).resolve().parent
    for seed in args.seeds:
        for steps in (5, 10, 20):
            flags = common + ["--seed", str(seed), "--steps", str(steps)]
            c = config(flags)
            checkpoint = Path(c.out_dir) / "checkpoint.pt"
            if checkpoint.exists():
                flags += ["--resume", str(checkpoint)]
            subprocess.run([sys.executable, str(root / "train.py"), *flags], check=True)
    subprocess.run(
        [sys.executable, str(root / "report.py"), "--tag", c.tag, "--seed", str(args.seeds[0])]
        + (["--preview"] if c.smoke else []),
        check=True,
    )


if __name__ == "__main__":
    main()
