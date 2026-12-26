"""Generate validated target presets for all four operator-unlocking tests.

Pilot runs must use a separate seed and output directory from main targets.
Output directories must not already exist; existing main results are never
overwritten.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys

# Allow running as `.venv/bin/python exp/generate_targets.py` from repo root.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from lib.target_gen import TargetGenConfig, TargetGenerationError, generate_target_suite


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Generate validated, diverse target presets and rendered audio "
            "for the four Dexed algorithm-1 operator-unlocking tests."
        )
    )
    parser.add_argument(
        "--seed",
        type=int,
        required=True,
        help="Non-negative master seed; fixed target set is reproducible from it.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="Fresh output directory (must not already exist).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Worker processes for candidate-pool evaluation (default: 1).",
    )
    parser.add_argument(
        "--pool-size",
        type=int,
        default=None,
        help="Override config pool size (candidates evaluated per test).",
    )
    parser.add_argument(
        "--n-per-test",
        type=int,
        default=None,
        help="Override number of selected targets per test (default: 8).",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help=(
            "Optional JSON config file (same schema as generator_config in "
            "manifest.json) to load prior and gate settings."
        ),
    )
    parser.add_argument(
        "--no-mrstft",
        action="store_true",
        help="Skip optional MRSTFT reference diagnostics for faster pilot runs.",
    )
    return parser.parse_args(argv)


def load_config(config_path: Path | None, args: argparse.Namespace) -> TargetGenConfig:
    if config_path is not None:
        with config_path.open("r", encoding="utf-8") as handle:
            config = TargetGenConfig.from_dict(json.load(handle))
    else:
        config = TargetGenConfig()

    overrides = {}
    if args.pool_size is not None:
        overrides["pool_size"] = args.pool_size
    if args.n_per_test is not None:
        overrides["n_per_test"] = args.n_per_test
    if overrides:
        config = replace(config, **overrides)
    return config


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        config = load_config(args.config, args)
        manifest = generate_target_suite(
            master_seed=args.seed,
            config=config,
            out_dir=args.out_dir,
            workers=args.workers,
            include_mrstft_diagnostics=not args.no_mrstft,
        )
    except (ValueError, FileExistsError, json.JSONDecodeError, TargetGenerationError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    print(f"Wrote target suite to {args.out_dir}")
    print(
        f"Config version: {config.config_version}; seed: {args.seed}; "
        f"pool size: {config.pool_size}; targets/test: {config.n_per_test}"
    )
    for test in manifest["tests"]:
        print(
            f"  {test['label']}: active proposal ops {test['active_ops_proposal']} "
            f"(zero-based {test['active_ops_zero_based']}), "
            f"{test['n_passed']}/{test['pool_size']} passed, "
            f"{test['n_unique_passed']} unique, "
            f"{len(test['targets'])} selected"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
