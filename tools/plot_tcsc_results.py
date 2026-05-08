#!/usr/bin/env python3
"""Generate TCSC paper-style diagnostic figures from result folders.

This script scans one or more run roots for history.json files and creates:
  - per-run metric panels
  - grouped curves for CIFAR-100 / Tiny-ImageNet-200 when recognized
  - baseline G_tau curves when baseline folders are recognized

Examples:
  python tools/plot_tcsc_results.py --roots code/cifar100/results/run_x --outdir figures
  python tools/plot_tcsc_results.py --roots code/tinyimage200/results/run_x code/cifar100/results/run_y --outdir figures
"""
import argparse
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def load_history(path: Path):
    try:
        obj = json.loads(path.read_text())
    except Exception:
        return None
    if not isinstance(obj, dict):
        return None
    n = max([len(v) for v in obj.values() if isinstance(v, list)] or [0])
    if n <= 0:
        return None
    epoch = obj.get("epoch", list(range(1, n + 1)))
    return obj, np.asarray(epoch, dtype=float)


def arr(hist, *keys):
    for k in keys:
        if k in hist and isinstance(hist[k], list):
            return np.asarray(hist[k], dtype=float)
    return None


def label_from_path(path: Path):
    s = str(path).lower()
    seed = "s?"
    for token in ["seed0", "seed1", "seed2", "seed3", "seed4"]:
        if token in s:
            seed = "s" + token[-1]
            break
    if "noalign" in s:
        variant = "noalign"
    elif "rescue" in s:
        variant = "rescue"
    elif "baseline" in s or "beta_" in s or "freebits" in s or "gmmvae" in s or "vqvae" in s or "vanilla" in s or "kl_anneal" in s:
        variant = path.parent.name
    else:
        variant = "full"
    return f"{variant}-{seed}"


def plot_group(items, key_names, ylabel, title, outpath, logy=False, hline0=False):
    plt.figure(figsize=(6.5, 4.0))
    for label, hist, epoch in items:
        y = arr(hist, *key_names)
        if y is None:
            continue
        x = epoch[: len(y)]
        plt.plot(x, y, label=label)
    if hline0:
        plt.axhline(0, linestyle="--", linewidth=1)
    if logy:
        plt.yscale("log")
    plt.xlabel("Epoch")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.legend(fontsize=7, ncol=2)
    plt.tight_layout()
    plt.savefig(outpath, dpi=220)
    plt.close()


def plot_per_run(path: Path, hist, epoch, outdir: Path):
    metrics = [
        (("margin_tau_raw", "Gtau"), r"$G_\tau$", False, True),
        (("student_mi_raw", "student_mi", "final_student_mi_raw"), "Student MI", True, False),
        (("align_raw", "align"), r"$L_{align}$", True, False),
        (("psnr",), "PSNR", False, False),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(15.5, 3.4))
    for ax, (keys, ylabel, logy, h0) in zip(axes, metrics):
        y = arr(hist, *keys)
        if y is not None:
            ax.plot(epoch[: len(y)], y)
        if h0:
            ax.axhline(0, linestyle="--", linewidth=1)
        if logy and y is not None and np.all(y > 0):
            ax.set_yscale("log")
        ax.set_title(ylabel)
        ax.set_xlabel("epoch")
    fig.suptitle(str(path.parent))
    fig.tight_layout()
    safe = "_".join(path.parent.parts[-4:]).replace("/", "_").replace(" ", "_")
    fig.savefig(outdir / f"run_panel_{safe}.png", dpi=180)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--roots", nargs="+", required=True)
    ap.add_argument("--outdir", required=True)
    args = ap.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    records = []
    for root in args.roots:
        for hp in Path(root).rglob("history.json"):
            loaded = load_history(hp)
            if loaded is None:
                continue
            hist, epoch = loaded
            label = label_from_path(hp)
            records.append((label, hp, hist, epoch))
            plot_per_run(hp, hist, epoch, outdir)

    # All recognized curves together.
    items = [(label, hist, epoch) for label, hp, hist, epoch in records]
    if items:
        plot_group(items, ("margin_tau_raw", "Gtau", "margin"), r"$G_\tau$ / margin",
                   "All runs: certificate margin", outdir / "all_runs_margin.png", hline0=True)
        plot_group(items, ("student_mi_raw", "student_mi"), "Student MI",
                   "All runs: student MI", outdir / "all_runs_student_mi.png", logy=True)
        plot_group(items, ("align_raw", "align"), r"$L_{align}$",
                   "All runs: alignment", outdir / "all_runs_align.png", logy=True)
        plot_group(items, ("psnr",), "PSNR",
                   "All runs: PSNR", outdir / "all_runs_psnr.png")

    print(f"[done] histories={len(records)} figures={outdir}")


if __name__ == "__main__":
    main()
