from __future__ import annotations

import json
from pathlib import Path

from waam_thermal.fem_legacy_audit import run_legacy_fem_readiness

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    summary = run_legacy_fem_readiness(ROOT)
    print(json.dumps(summary, indent=2))
    print(f"Saved Stage 4.1 readiness outputs to: {ROOT / 'results' / 'stage4_1_readiness'}")


if __name__ == "__main__":
    main()
