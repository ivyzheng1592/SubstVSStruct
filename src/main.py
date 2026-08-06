"""Command-line entry point for SubstanceVSStructure experiments."""
import argparse
from datetime import datetime

import torch

import hyper_params as hp
from runner import run_experiment


def _parse_runs(run_spec: str) -> range:
    """Accept `N` or Python-range syntax such as `0:5` and `1:5:2`."""
    # Split a colon-delimited range specification.
    if ":" in run_spec:
        parts = [int(part) for part in run_spec.split(":")]
        if len(parts) not in (2, 3):
            raise ValueError(f"Invalid run specification: {run_spec}")
        return range(*parts)
    return range(int(run_spec))


def _resolve_trial_num(trial_num: str | None) -> str:
    return trial_num or datetime.now().strftime("%Y%m%d%H%M")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run SubstanceVSStructure experiments.")
    parser.add_argument(
        "--trial-num", default=None,
        help="Output identifier; defaults to YYYYMMDDHHMM.")
    parser.add_argument(
        "--runs", default="2",
        help="Run count or range: 2, 0:5, or 1:5:2.")
    parser.add_argument(
        "--device", choices=("cpu", "cuda"),
        default=None)
    parser.add_argument(
        "--n-epochs", type=int,
        default=None)
    parser.add_argument(
        "--save-epochs", type=int,
        default=None)
    parser.add_argument(
        "--base-seed", type=int,
        default=None)
    parser.add_argument(
        "--run-mode", choices=("train and evaluate", "tuning", "inspection"),
        default=None)
    return parser


def main() -> None:
    args = _build_parser().parse_args()

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was selected but is unavailable; use --device cpu.")
    if args.device is not None:
        hp.device = args.device
    if args.n_epochs is not None:
        hp.n_epochs = args.n_epochs
    if args.save_epochs is not None:
        hp.save_epochs = args.save_epochs
    if args.base_seed is not None:
        hp.base_seed = args.base_seed
    if args.run_mode is not None:
        hp.run_mode = args.run_mode

    runs = _parse_runs(args.runs)
    trial_num = _resolve_trial_num(args.trial_num)
    conditions = hp.conditions_variant if hp.is_variant else hp.conditions_original

    print(
        f"Running trial={trial_num}, mode={hp.run_mode}, "
        f"conditions={conditions}, runs={list(runs)}, "
        f"device={hp.device}"
    )

    run_experiment(trial_num, runs)


if __name__ == "__main__":
    main()
