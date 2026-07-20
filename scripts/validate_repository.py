from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
GITHUB_FILE_LIMIT_BYTES = 100 * 1024 * 1024


def fail(message: str) -> None:
    raise AssertionError(message)


def require(path: Path) -> Path:
    if not path.exists():
        fail(f"Required repository file is missing: {path.relative_to(ROOT)}")
    return path


def main() -> None:
    required = [
        ROOT / "README.md",
        ROOT / "LICENSE",
        ROOT / "DATA_LICENSE.md",
        ROOT / "CITATION.cff",
        ROOT / "configs" / "experiment.json",
        ROOT / "data" / "raw" / "W2_180A_S0.csv",
        ROOT / "results" / "stage1_final" / "Accepted_Thermal_Layer_Events.csv",
        ROOT / "results" / "stage2_final" / "Causal_Next_Event_Dataset.csv",
        ROOT / "results" / "stage3_final" / "Stage3_Summary.json",
        ROOT / "results" / "stage4_6_final_synthesis" / "Stage4_6_Final_Summary.json",
        ROOT / "assets" / "waam-banner.png",
        ROOT / "assets" / "waam-geometry.svg",
        ROOT / "assets" / "waam-pipeline.svg",
    ]
    for path in required:
        require(path)

    oversized = [
        path
        for path in ROOT.rglob("*")
        if path.is_file() and path.stat().st_size >= GITHUB_FILE_LIMIT_BYTES
    ]
    if oversized:
        joined = ", ".join(str(path.relative_to(ROOT)) for path in oversized)
        fail(f"GitHub-incompatible files at or above 100 MiB: {joined}")

    config = json.loads((ROOT / "configs" / "experiment.json").read_text(encoding="utf-8"))
    sensors = config["experiment"]["sensor_mapping"]
    expected_coordinates = {
        "D1": (75.0, -20.0, -5.0),
        "D2": (75.0, -40.0, -5.0),
        "U1": (75.0, 20.0, -5.0),
        "U2": (75.0, 40.0, -5.0),
    }
    for sensor, expected in expected_coordinates.items():
        actual = (
            float(sensors[sensor]["x_mm"]),
            float(sensors[sensor]["lateral_offset_mm"]),
            float(sensors[sensor]["z_mm"]),
        )
        if actual != expected:
            fail(f"Unexpected {sensor} coordinate: {actual}; expected {expected}")

    events = pd.read_csv(ROOT / "results" / "stage1_final" / "Accepted_Thermal_Layer_Events.csv")
    forecast = pd.read_csv(ROOT / "results" / "stage2_final" / "Causal_Next_Event_Dataset.csv")
    if len(events) != 76:
        fail(f"Expected 76 accepted thermal cycles, found {len(events)}")
    if len(forecast) != 71:
        fail(f"Expected 71 forecasting records, found {len(forecast)}")
    if set(forecast["build_id"]) != {"W1", "W2", "W3"}:
        fail("The main forecasting dataset must contain exactly W1, W2 and W3")

    stage3 = json.loads(
        (ROOT / "results" / "stage3_final" / "Stage3_Summary.json").read_text(encoding="utf-8")
    )
    if stage3["best_causal_model_by_mae"] != "PhysicsResidualRidgeCausal":
        fail("Locked primary causal model changed unexpectedly")

    final_summary = json.loads(
        (
            ROOT
            / "results"
            / "stage4_6_final_synthesis"
            / "Stage4_6_Final_Summary.json"
        ).read_text(encoding="utf-8")
    )
    if final_summary["status"] != "completed_final_project_lock":
        fail("Stage 4.6 final project lock is missing")
    if final_summary["independent_successful_builds"] != 3:
        fail("Expected three independent successful builds")

    largest = max(
        (path for path in ROOT.rglob("*") if path.is_file()),
        key=lambda path: path.stat().st_size,
    )

    print("WAAM repository validation passed")
    print(f"  accepted thermal cycles: {len(events)}")
    print(f"  next-event forecasting records: {len(forecast)}")
    print(f"  independent successful builds: {final_summary['independent_successful_builds']}")
    print(f"  primary model: {stage3['best_causal_model_by_mae']}")
    print(f"  largest tracked file candidate: {largest.relative_to(ROOT)} ({largest.stat().st_size / 1048576:.2f} MiB)")
    print("  no file reaches the GitHub 100 MiB individual-file limit")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"Repository validation failed: {exc}", file=sys.stderr)
        raise
