"""Run one frozen MAPPO/RS/EG pilot configuration."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from egmappo.train.runner import METHOD_FLAGS, run_experiment


ALLOWED_RUN_SEEDS = (
    11, 12, 13,
    21, 22, 23, 24, 25, 26, 27, 28, 29, 30,
    31, 32, 33,
    41, 42, 43, 44, 45,
)
ALLOWED_METHODS = tuple(METHOD_FLAGS)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", required=True, choices=ALLOWED_METHODS)
    parser.add_argument("--seed", required=True, type=int, choices=ALLOWED_RUN_SEEDS)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--config", type=Path, default=Path("configs/egmappo.yaml"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/pilot"))
    parser.add_argument("--iterations", type=int)
    parser.add_argument("--checkpoint-iterations", type=int, nargs="*")
    parser.add_argument("--audit-gradient-scale", action="store_true")
    parser.add_argument("--eg-gradient-cap-kappa", type=float)
    parser.add_argument("--egv3-kappa0", type=float)
    parser.add_argument("--risk-penalty-lambda", type=float)
    args = parser.parse_args()
    result = run_experiment(
        method=args.method,
        seed=args.seed,
        config_path=args.config,
        output_dir=args.output_dir,
        device=args.device,
        iterations_override=args.iterations,
        checkpoint_iterations=args.checkpoint_iterations,
        audit_gradient_scale=args.audit_gradient_scale,
        eg_gradient_cap_kappa_override=args.eg_gradient_cap_kappa,
        egv3_kappa0_override=args.egv3_kappa0,
        risk_penalty_lambda_override=args.risk_penalty_lambda,
    )
    print(result["metrics"])


if __name__ == "__main__":
    main()
