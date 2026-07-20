from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "run_stage1.py"), "--output-dir", str(ROOT / "results" / "stage1_final")],
        check=True,
        cwd=ROOT,
    )
    subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "run_stage2.py"), "--stage1-dir", str(ROOT / "results" / "stage1_final"), "--output-dir", str(ROOT / "results" / "stage2_final")],
        check=True,
        cwd=ROOT,
    )


if __name__ == "__main__":
    main()
