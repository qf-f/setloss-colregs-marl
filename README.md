# SetLoss: Set-Valued Expert Guidance for COLREGs-Informed Multi-Agent RL in Ship Collision Avoidance

Reference implementation, configs, and evaluation/analysis code for the paper
*"Set-Valued Expert Guidance for COLREGs-Informed Multi-Agent Reinforcement
Learning in Ship Collision Avoidance."*

**What this studies.** We compare the *form* of a COLREGs expert signal used to
guide MAPPO: a point-valued target (Point-EG) that supervises one expert action,
versus a set-valued target (**SetLoss**) that supervises the total policy
probability on a rule-derived, direction-consistent action set while leaving the
choice of magnitude to the task objective. It is a controlled study of
supervision granularity and its trade-offs — **not** a claim of state-of-the-art
safety. Results include an honest safety/compliance trade-off; see the paper.

## Install
```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```
Tested with Python 3.10, PyTorch 2.7.1 (CUDA 11.8), PettingZoo 1.25.0,
Gymnasium 1.2.3, NumPy 1.26.4, SciPy.

## Reproduce
Training (one matched seed, all methods share backbone/reward/gate/schedule):
```bash
python egmappo/scripts/run.py --config configs/setloss_full20.yaml --seed 0
```
Frozen difficulty-suite (1,440 scenarios) evaluation of a checkpoint:
```bash
python egmappo/scripts/hard_eval.py --config configs/setloss_full20.yaml
```
Paired statistics + figures (runs on whatever is already computed; degrades
gracefully if the hard-suite is not yet generated):
```bash
python analysis/reviewerproof_stats.py --root egmappo/results/setloss_full20 --out analysis_out
python analysis/make_paper_figures.py  --root egmappo/results/setloss_full20 --out analysis_out
```
Distilled per-seed metrics for every batch are in `results/metrics_all.csv`
(the raw per-episode eval dumps are archived on Zenodo — see Data availability).

## Layout
```
egmappo/egmappo/   core: env, MAPPO, expert (Point-EG + SetLoss), risk gate
egmappo/scripts/   run, hard_eval, matrix, and analysis scripts
egmappo/tests/     unit tests (COLREGs classifier, losses, compliance, ...)
configs/           setloss_*.yaml (seeds, budget, gate, schedule, gradient cap)
results/           distilled per-seed metrics + learning curves
analysis/          reviewer-proofing stats + figure scripts
```

## Citation
See `CITATION.cff`. If you use this code, please cite the paper and this repository (Zenodo DOI below).

## License
MIT — see `LICENSE`.
