from __future__ import annotations

import argparse
import json
from pathlib import Path

from waam_thermal.sensor_pinn import run_stage4_2

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the Stage 4.2 sensor-constrained inverse PINN baseline.")
    parser.add_argument("--epochs", type=int, default=None, help="Optional epoch override for diagnostics.")
    args = parser.parse_args()
    summary = run_stage4_2(ROOT, epochs_override=args.epochs)
    print(json.dumps(summary, indent=2))
    print(f"Saved Stage 4.2 outputs to: {ROOT / 'results' / 'stage4_2_sensor_pinn'}")


if __name__ == "__main__":
    main()
