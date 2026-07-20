from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    """Backward-compatible alias for the core causal WAAM pipeline."""
    subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "run_pipeline.py"), "--profile", "core"],
        cwd=ROOT,
        check=True,
    )


if __name__ == "__main__":
    main()
