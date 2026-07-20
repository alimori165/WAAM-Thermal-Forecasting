from __future__ import annotations

import argparse
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

CACHE_NAMES = {"__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Remove local caches without deleting locked research results.")
    parser.add_argument("--dry-run", action="store_true", help="List removable paths without deleting them.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    paths = [path for path in ROOT.rglob("*") if path.is_dir() and path.name in CACHE_NAMES]
    for path in paths:
        print(path.relative_to(ROOT))
        if not args.dry_run:
            shutil.rmtree(path, ignore_errors=True)
    print(f"{'Would remove' if args.dry_run else 'Removed'} {len(paths)} cache directories.")


if __name__ == "__main__":
    main()
