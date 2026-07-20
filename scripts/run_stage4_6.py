from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from waam_thermal.final_synthesis import default_paths, run_stage4_6
from waam_thermal.hybrid_gate import run_stage4_5


def main() -> None:
    paths = default_paths(ROOT)
    if not paths.stage4_5_predictions.exists():
        print("Stage 4.5 prediction rows are missing; regenerating Stage 4.5 first...")
        run_stage4_5(ROOT)
    summary = run_stage4_6(ROOT)
    print(json.dumps(summary, indent=2))
    print(f"Saved Stage 4.6 outputs to: {paths.output_dir}")


if __name__ == "__main__":
    main()
