from __future__ import annotations

import argparse
import json
from pathlib import Path

from waam_thermal.multibuild_pinn import run_stage4_3

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Stage 4.3 conditional multi-build PINN with LOBO validation.")
    parser.add_argument("--data-epochs", type=int, default=None)
    parser.add_argument("--physics-epochs", type=int, default=None)
    args = parser.parse_args()
    summary = run_stage4_3(ROOT, args.data_epochs, args.physics_epochs)
    print(json.dumps(summary, indent=2))
    print(f"Saved Stage 4.3 outputs to: {ROOT / 'results' / 'stage4_3_multibuild_pinn'}")


if __name__ == "__main__":
    main()
