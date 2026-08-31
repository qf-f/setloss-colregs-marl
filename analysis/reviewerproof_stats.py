#!/usr/bin/env python3
"""Reviewer-proofing paired statistics for the SetLoss comparison.

Generalises egmappo/scripts/analyze_setloss_full20.py so it:
  * auto-discovers the matched seeds actually present (runs on a partial batch);
  * runs on train (continuous) metrics now, and adds hard-suite metrics per seed
    only where the 1,440-scenario hard_eval JSON exists;
  * for every metric and every pairwise comparison reports the mean/median delta,
    a 20k paired percentile-bootstrap 95% CI, a Wilcoxon signed-rank p-value
    (falls back to an exact sign test if SciPy is missing), Cohen's dz effect
    size, a leave-one-seed-out sign-stability check, and +/-/0 counts.

Primary comparison is SetLoss - Point-EG. Collision / below-6m / min-sep deltas
are reported so a positive collision delta always means "more collisions = worse".

Usage:
  python reviewerproof_stats.py --root egmappo/results/setloss_full20 --out analysis_out
"""
from __future__ import annotations
import argparse, csv, json, math, statistics
from pathlib import Path
import numpy as np

try:
    from scipy.stats import wilcoxon
    _HAVE_SCIPY = True
except Exception:
    _HAVE_SCIPY = False

METHODS = ("mappo", "eg", "setloss")            # eg == Point-EG
LABEL = {"mappo": "MAPPO", "eg": "Point-EG", "setloss": "SetLoss"}
ENCOUNTERS = ("head_on", "crossing", "overtaking")
DIFFS = ("0.0", "0.2", "0.4", "0.6", "0.8", "1.0")
COMPARISONS = (
    ("SetLoss-PointEG", "setloss", "eg"),       # the claim: set vs point
    ("SetLoss-MAPPO", "setloss", "mappo"),
    ("PointEG-MAPPO", "eg", "mappo"),
)
BOOTSTRAPS = 20_000
BOOT_SEED = 20260831
HEADLINE = ("train_auc", "train_success", "train_collision", "train_compliance",
            "hard_success", "hard_collision", "hard_min_sep_mean", "hard_below_6m",
            "hard_adherence", "hard_head_on_success", "hard_crossing_success",
            "hard_overtaking_success", "hard_head_on_collision",
            "hard_crossing_collision", "hard_overtaking_collision")


def _load(p): return json.loads(Path(p).read_text(encoding="utf-8"))


def discover_seeds(root: Path):
    per = {}
    for m in METHODS:
        s = set()
        for d in root.glob(f"{m}_seed*"):
            if (d / f"{d.name}.json").exists():
                try: s.add(int(d.name.split("seed")[-1]))
                except ValueError: pass
        per[m] = s
    train = sorted(set.intersection(*per.values())) if all(per.values()) else []
    hard = [s for s in train if all((root / "hard_eval" / f"{m}_seed{s}.json").exists()
                                    for m in METHODS)]
    return train, hard


def train_metrics(root, m, seed):
    stem = f"{m}_seed{seed}"
    t = _load(root / stem / f"{stem}.json")["metrics"]
    return {"train_auc": float(t["auc"]), "train_success": float(t["success_rate"]),
            "train_collision": float(t["collision_rate"]),
            "train_compliance": float(t["compliance_mean"])}


def hard_metrics(root, m, seed):
    h = _load(root / "hard_eval" / f"{m}_seed{seed}.json")
    s = h["summary"]; out = {
        "hard_success": float(s["success_rate"]), "hard_collision": float(s["collision_rate"]),
        "hard_adherence": float(s["process_adherence_rate"]),
        "hard_min_sep_mean": float(s["min_separation"]["mean"]),
        "hard_below_6m": float(s["min_separation"]["below_6m_rate"])}
    for e in ENCOUNTERS:
        be = h["by_encounter"][e]
        out[f"hard_{e}_success"] = float(be["success_rate"])
        out[f"hard_{e}_collision"] = float(be["collision_rate"])
    for d in DIFFS:
        bd = h.get("by_difficulty", {}).get(d)
        if bd:
            out[f"hard_d{d}_success"] = float(bd["success_rate"])
            out[f"hard_d{d}_collision"] = float(bd["collision_rate"])
    return out


def collect(root, train_seeds, hard_seeds):
    data = {}   # (method, seed) -> {metric: value}
    for seed in train_seeds:
        for m in METHODS:
            row = train_metrics(root, m, seed)
            if seed in hard_seeds:
                row.update(hard_metrics(root, m, seed))
            data[(m, seed)] = row
    metrics = []
    seen = set()
    for m, seed in data:
        for k in data[(m, seed)]:
            if k not in seen:
                seen.add(k); metrics.append(k)
    return data, metrics


def sign_test_p(deltas):
    pos = sum(d > 0 for d in deltas); neg = sum(d < 0 for d in deltas); n = pos + neg
    if n == 0: return 1.0
    k = min(pos, neg)
    c = sum(math.comb(n, i) for i in range(0, k + 1))
    return min(1.0, 2 * c / (2 ** n))


def analyse(data, metrics, train_seeds, hard_seeds, out: Path):
    out.mkdir(parents=True, exist_ok=True)
    # method means
    mean_rows = []
    for m in METHODS:
        rec = {"method": LABEL[m]}
        for met in metrics:
            vals = [data[(m, s)][met] for s in (hard_seeds if met.startswith("hard_") else train_seeds)
                    if met in data[(m, s)]]
            if vals:
                rec[f"{met}_mean"] = statistics.fmean(vals)
                rec[f"{met}_sd"] = statistics.stdev(vals) if len(vals) > 1 else 0.0
        mean_rows.append(rec)
    _csv(out / "method_means.csv", mean_rows)

    delta_rows, summary_rows = [], []
    for ci, (label, cand, base) in enumerate(COMPARISONS):
        for mi, met in enumerate(metrics):
            seeds = hard_seeds if met.startswith("hard_") else train_seeds
            deltas = []
            for s in seeds:
                if met in data[(cand, s)] and met in data[(base, s)]:
                    dv = data[(cand, s)][met] - data[(base, s)][met]
                    deltas.append(dv)
                    delta_rows.append({"comparison": label, "metric": met, "seed": s,
                                       "candidate": LABEL[cand], "baseline": LABEL[base],
                                       "candidate_value": data[(cand, s)][met],
                                       "baseline_value": data[(base, s)][met], "delta": dv})
            if not deltas:
                continue
            arr = np.asarray(deltas, float)
            rng = np.random.default_rng(BOOT_SEED + ci * 100 + mi)
            boot = arr[rng.integers(0, len(arr), size=(BOOTSTRAPS, len(arr)))].mean(1)
            lo, hi = np.percentile(boot, [2.5, 97.5])
            if np.all(arr == 0):
                stat, p, test = 0.0, 1.0, "none(all-zero)"
            elif _HAVE_SCIPY:
                r = wilcoxon(arr, zero_method="wilcox", alternative="two-sided", method="auto")
                stat, p, test = float(r.statistic), float(r.pvalue), "wilcoxon"
            else:
                stat, p, test = float("nan"), sign_test_p(deltas), "sign-test"
            sd = statistics.stdev(deltas) if len(deltas) > 1 else 0.0
            dz = (statistics.fmean(deltas) / sd) if sd > 0 else float("nan")
            loso = [statistics.fmean(deltas[:i] + deltas[i + 1:]) for i in range(len(deltas))] \
                if len(deltas) > 1 else [statistics.fmean(deltas)]
            m0 = statistics.fmean(deltas)
            sign_stable = all((x > 0) == (m0 > 0) for x in loso) if m0 != 0 else True
            summary_rows.append({
                "comparison": label, "metric": met, "n": len(deltas),
                "mean_delta": m0, "median_delta": statistics.median(deltas),
                "ci95_low": float(lo), "ci95_high": float(hi),
                "ci_excludes_0": bool(lo > 0 or hi < 0),
                "test": test, "stat": stat, "pvalue": p, "cohens_dz": dz,
                "loso_min": min(loso), "loso_max": max(loso), "loso_sign_stable": sign_stable,
                "positive": sum(d > 0 for d in deltas), "negative": sum(d < 0 for d in deltas),
                "zero": sum(d == 0 for d in deltas)})
    _csv(out / "per_seed_deltas.csv", delta_rows)
    _csv(out / "paired_summary.csv", summary_rows)
    _report(out, mean_rows, summary_rows, train_seeds, hard_seeds)
    return summary_rows


def _csv(path, rows):
    if not rows:
        return
    cols = list({k for r in rows for k in r})
    order = ["comparison", "metric", "method", "seed", "n"]
    cols = [c for c in order if c in cols] + [c for c in cols if c not in order]
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows(rows)


def _f(v, d=4):
    try: return f"{float(v):.{d}f}"
    except Exception: return str(v)


def _report(out, mean_rows, summary_rows, train_seeds, hard_seeds):
    L = ["# SetLoss reviewer-proofing statistics", "",
         f"Statistical unit = training seed. Matched train seeds: {len(train_seeds)} "
         f"({train_seeds}). Seeds with hard-suite: {len(hard_seeds)} ({hard_seeds}).",
         f"Wilcoxon backend: {'scipy' if _HAVE_SCIPY else 'sign-test fallback (install scipy)'}. "
         "Bootstrap = 20,000 paired percentile resamples. All deltas are candidate - baseline; "
         "a positive collision / below-6m delta means the candidate is WORSE.", "",
         "## Method means", "",
         "| Method | AUC | Train succ | Train coll | Compliance | Hard succ | Hard coll | Hard min-sep | Hard adher |",
         "|---|--:|--:|--:|--:|--:|--:|--:|--:|"]
    for r in mean_rows:
        g = lambda k: _f(r[k + "_mean"]) + "±" + _f(r.get(k + "_sd", 0)) if k + "_mean" in r else "-"
        L.append(f"| {r['method']} | {g('train_auc')} | {g('train_success')} | {g('train_collision')} "
                 f"| {g('train_compliance')} | {g('hard_success')} | {g('hard_collision')} "
                 f"| {g('hard_min_sep_mean')} | {g('hard_adherence')} |")
    L += ["", "## Paired comparisons (headline metrics)", "",
          "| Comparison | Metric | mean Δ | 95% CI | CI≠0 | p (test) | dz | LOSO sign stable | +/-/0 |",
          "|---|---|--:|--|:--:|--|--:|:--:|--:|"]
    for r in summary_rows:
        if r["metric"] not in HEADLINE:
            continue
        L.append(f"| {r['comparison']} | {r['metric']} | {_f(r['mean_delta'])} "
                 f"| [{_f(r['ci95_low'])}, {_f(r['ci95_high'])}] | {'yes' if r['ci_excludes_0'] else 'no'} "
                 f"| {_f(r['pvalue'],3)} ({r['test']}) | {_f(r['cohens_dz'],2)} "
                 f"| {'yes' if r['loso_sign_stable'] else 'NO'} "
                 f"| {r['positive']}/{r['negative']}/{r['zero']} |")
    L += ["", "## How to word this in the paper (honest bounds)", "",
          "- Report the mean delta WITH its 95% CI. Where `CI≠0` is `no`, write "
          "\"higher/lower mean, not statistically separated (95% CI includes zero)\" — "
          "do NOT write \"significantly\" or \"consistently improves\".",
          "- Where `LOSO sign stable` is `NO`, state that the aggregate sign flips when a "
          "single seed is removed (name the driving seed from per_seed_deltas.csv).",
          "- The claim of the paper is the SetLoss-PointEG row (set vs point target); "
          "SetLoss-MAPPO mixes in the effect of expert guidance in general.",
          "- Keep collision / min-sep / compliance deltas visible even when unfavourable; "
          "disclosing the trade-off is what removes the reviewer's strongest attack."]
    (out / "REPORT.md").write_text("\n".join(L), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="batch dir, e.g. egmappo/results/setloss_full20")
    ap.add_argument("--out", default="analysis_out")
    a = ap.parse_args()
    root = Path(a.root)
    train_seeds, hard_seeds = discover_seeds(root)
    if not train_seeds:
        raise SystemExit(f"no matched seeds with all of {METHODS} under {root}")
    data, metrics = collect(root, train_seeds, hard_seeds)
    rows = analyse(data, metrics, train_seeds, hard_seeds, Path(a.out))
    print(f"train seeds={len(train_seeds)} hard seeds={len(hard_seeds)} "
          f"metrics={len(metrics)} comparisons written -> {a.out}/")
    for r in rows:
        if r["comparison"] == "SetLoss-PointEG" and r["metric"] in ("train_auc", "hard_success", "hard_collision"):
            print(f"  [{r['metric']}] meanΔ={r['mean_delta']:+.4f} CI[{r['ci95_low']:+.4f},"
                  f"{r['ci95_high']:+.4f}] p={r['pvalue']:.3f} +/-/0={r['positive']}/{r['negative']}/{r['zero']}")


if __name__ == "__main__":
    main()
