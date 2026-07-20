from __future__ import annotations

import json
from pathlib import Path

from waam_thermal.hybrid_gate import run_stage4_5

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    summary = run_stage4_5(ROOT)
    print(json.dumps(summary, indent=2))
    print(f"Saved Stage 4.5 outputs to: {ROOT / 'results' / 'stage4_5_hybrid_gate'}")


if __name__ == "__main__":
    main()
