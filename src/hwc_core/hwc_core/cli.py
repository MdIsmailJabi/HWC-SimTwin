"""Command line: hwc-sim run <experiment.yaml> [--root DIR] [--run-id ID]"""
from __future__ import annotations

import argparse
from pathlib import Path

from .runner import run_experiment


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="hwc-sim")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run"); r.add_argument("experiment", type=Path)
    r.add_argument("--root", type=Path, default=Path.cwd()); r.add_argument("--run-id"); r.add_argument("--out", type=Path)
    a = ap.parse_args(argv)
    d = run_experiment(a.experiment.resolve(), a.root.resolve(), a.out, a.run_id)
    print(d)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
