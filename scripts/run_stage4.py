from __future__ import annotations

import json
from pathlib import Path

from waam_thermal.pinn_readiness import run_stage4

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    summary = run_stage4(ROOT)
    print(json.dumps(summary, indent=2))
    print(f"Saved Stage 4.0 outputs to: {ROOT / 'results' / 'stage4_0'}")


if __name__ == "__main__":
    main()
