#!/usr/bin/env python3
"""Reviewer-proofing figures for the SetLoss paper.

Reads the per_seed_deltas.csv written by reviewerproof_stats.py (and, optionally,
the *_curve.csv learning curves in the batch dir) and produces:
  1. per-seed paired scatter (baseline vs candidate) for headline metrics, which
     exposes the "helps weak baselines" pattern and any single driving seed;
  2. an encounter x metric mean-delta heatmap (where the effect / cost lives);
  3. mean +/- sd learning curves per method (best-effort; skipped if no curves).

matplotlib is optional: if it is not installed the script prints a note and exits
cleanly. Usage:
  python make_paper_figures.py --deltas analysis_out/per_seed_deltas.csv \
      --root egmappo/results/setloss_full20 --out analysis_out
"""
from __future__ import annotations
import argparse, csv, glob, os
from collections import defaultdict
from pathlib import Path

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except Exception:
    plt = None


def read_deltas(path):
    rows = []
    with open(path, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            for k in ("seed",):
                r[k] = int(float(r[k]))
            for k in ("candidate_value", "baseline_value", "delta"):
                r[k] = float(r[k])
            rows.append(r)
    return rows


def scatter(rows, comparison, metrics, out):
    sel = [r for r in rows if r["comparison"] == comparison and r["metric"] in metrics]
    if not sel:
        return
    metrics = [m for m in metrics if any(r["metric"] == m for r in sel)]
    fig, axes = plt.subplots(1, len(metrics), figsize=(4.2 * len(metrics), 4.0), squeeze=False)
    for ax, met in zip(axes[0], metrics):
        pts = [r for r in sel if r["metric"] == met]
        xs = [p["baseline_value"] for p in pts]; ys = [p["candidate_value"] for p in pts]
        lo = min(xs + ys); hi = max(xs + ys); pad = (hi - lo) * 0.08 or 0.01
        ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], "--", color="#888", lw=1)
        ax.scatter(xs, ys, s=42, color="#2c7fb8", zorder=3, edgecolor="white")
        for p in pts:
            ax.annotate(str(p["seed"]), (p["baseline_value"], p["candidate_value"]),
                        fontsize=7, xytext=(3, 3), textcoords="offset points")
        cand = pts[0]["candidate"]; base = pts[0]["baseline"]
        ax.set_xlabel(f"{base}"); ax.set_ylabel(f"{cand}"); ax.set_title(met, fontsize=10)
        ax.set_aspect("equal", "box")
    fig.suptitle(f"{comparison}: per-seed paired values (points above y=x favour candidate)", fontsize=11)
    fig.tight_layout()
    p = out / f"scatter_{comparison}.png"; fig.savefig(p, dpi=150); plt.close(fig)
    print("wrote", p)


def heatmap(rows, comparison, out):
    encs = ["head_on", "crossing", "overtaking"]
    kinds = ["success", "collision"]
    grid = {}
    for e in encs:
        for k in kinds:
            met = f"hard_{e}_{k}"
            ds = [r["delta"] for r in rows if r["comparison"] == comparison and r["metric"] == met]
            grid[(e, k)] = (sum(ds) / len(ds)) if ds else None
    if all(v is None for v in grid.values()):
        print("no hard per-encounter deltas yet; skipping heatmap")
        return
    import numpy as np
    M = np.array([[grid[(e, k)] if grid[(e, k)] is not None else np.nan for k in kinds] for e in encs])
    fig, ax = plt.subplots(figsize=(4.2, 3.6))
    vmax = np.nanmax(np.abs(M)) or 0.01
    im = ax.imshow(M, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
    ax.set_xticks(range(len(kinds))); ax.set_xticklabels([f"Δ {k}" for k in kinds])
    ax.set_yticks(range(len(encs))); ax.set_yticklabels(encs)
    for i in range(len(encs)):
        for j in range(len(kinds)):
            if not np.isnan(M[i, j]):
                ax.text(j, i, f"{M[i,j]:+.3f}", ha="center", va="center", fontsize=9)
    ax.set_title(f"{comparison}: mean Δ by encounter\n(red = candidate worse on collision / better on success)", fontsize=9)
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    p = out / f"heatmap_{comparison}.png"; fig.savefig(p, dpi=150); plt.close(fig)
    print("wrote", p)


def learning_curves(root, out):
    import numpy as np
    files = glob.glob(str(Path(root) / "*_seed*" / "*_curve.csv"))
    if not files:
        print("no *_curve.csv found; skipping learning curves")
        return
    by_method = defaultdict(list)
    xcol = ycol = None
    for fp in files:
        m = Path(fp).name.split("_seed")[0].upper()
        with open(fp, encoding="utf-8-sig") as f:
            rd = csv.reader(f); header = next(rd)
            hl = [h.lower() for h in header]
            if xcol is None:
                xcol = next((i for i, h in enumerate(hl) if h in ("update", "step", "iter", "iteration", "idx")), 0)
                ycol = next((i for i, h in enumerate(hl) if "auc" in h or "success" in h), 1 if len(header) > 1 else 0)
                yname = header[ycol]
            xs, ys = [], []
            for row in rd:
                try:
                    xs.append(float(row[xcol])); ys.append(float(row[ycol]))
                except (ValueError, IndexError):
                    pass
        if ys:
            by_method[m].append((xs, ys))
    if not by_method:
        print("curves unparsable; skipping"); return
    fig, ax = plt.subplots(figsize=(5.2, 3.8))
    colors = {"MAPPO": "#555", "EG": "#e6801a", "SETLOSS": "#2ca25f"}
    for m, series in by_method.items():
        n = min(len(y) for _, y in series)
        Y = np.array([y[:n] for _, y in series]); X = series[0][0][:n]
        mean = Y.mean(0); sd = Y.std(0)
        ax.plot(X, mean, label=LABELS.get(m, m), color=colors.get(m, None))
        ax.fill_between(X, mean - sd, mean + sd, alpha=0.15, color=colors.get(m, None))
    ax.set_xlabel("update"); ax.set_ylabel(yname); ax.legend(); ax.set_title("Learning curves (mean ± sd across seeds)", fontsize=10)
    fig.tight_layout()
    p = out / "learning_curves.png"; fig.savefig(p, dpi=150); plt.close(fig)
    print("wrote", p)


LABELS = {"MAPPO": "MAPPO", "EG": "Point-EG", "SETLOSS": "SetLoss"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--deltas", default="analysis_out/per_seed_deltas.csv")
    ap.add_argument("--root", default=None, help="batch dir for *_curve.csv (optional)")
    ap.add_argument("--out", default="analysis_out")
    a = ap.parse_args()
    if plt is None:
        print("matplotlib not installed -> `pip install matplotlib` to draw figures. "
              "The CSVs from reviewerproof_stats.py already contain all the numbers.")
        return
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rows = read_deltas(a.deltas)
    for comp in ("SetLoss-MAPPO", "SetLoss-PointEG"):
        scatter(rows, comp, ["train_auc", "train_success", "hard_success"], out)
        heatmap(rows, comp, out)
    if a.root:
        learning_curves(a.root, out)


if __name__ == "__main__":
    main()
