from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

CORE_STAGES = [
    "run_stage1.py",
    "run_stage2.py",
    "run_stage3.py",
    "run_final_validation.py",
]

PINN_STAGES = [
    "run_stage4.py",
    "run_stage4_1_readiness.py",
    "run_stage4_2.py",
    "run_stage4_3.py",
    "run_stage4_4.py",
    "run_stage4_5.py",
    "run_stage4_6.py",
]


def run_stage(script_name: str) -> None:
    command = [sys.executable, str(ROOT / "scripts" / script_name)]
    print(f"\n=== Running {script_name} ===", flush=True)
    subprocess.run(command, cwd=ROOT, check=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the audited WAAM thermal modelling pipeline."
    )
    parser.add_argument(
        "--profile",
        choices=("core", "pinn", "full"),
        default="core",
        help=(
            "core: Stages 1-3 and final validation; "
            "pinn: Stage 4 readiness through Stage 4.6; "
            "full: every stage"
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    stages: list[str]
    if args.profile == "core":
        stages = CORE_STAGES
    elif args.profile == "pinn":
        stages = PINN_STAGES
    else:
        stages = [*CORE_STAGES, *PINN_STAGES]

    for stage in stages:
        run_stage(stage)

    print(f"\nCompleted WAAM pipeline profile: {args.profile}")


if __name__ == "__main__":
    main()
