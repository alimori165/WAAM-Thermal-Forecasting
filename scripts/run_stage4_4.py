from __future__ import annotations

import json
from pathlib import Path

from waam_thermal.fewshot_pinn import run_stage4_4

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    summary = run_stage4_4(ROOT)
    print(json.dumps(summary, indent=2))
    print(f"Saved Stage 4.4 outputs to: {ROOT / 'results' / 'stage4_4_fewshot_pinn'}")


if __name__ == "__main__":
    main()
