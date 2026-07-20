from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from waam_thermal.pinn_readiness import (
    REQUIRED_FEM_COLUMNS,
    audit_legacy_apdl,
    build_geometry_manifest,
    build_provisional_source_schedule,
    canonicalize_fem_export,
    load_json,
    sensor_coordinate_table,
)

ROOT = Path(__file__).resolve().parents[1]


def configs():
    return load_json(ROOT / "configs" / "experiment.json"), load_json(ROOT / "configs" / "pinn_stage4.json")


def test_stage4_locked_sensor_coordinates():
    experiment, stage4 = configs()
    geometry = build_geometry_manifest(experiment, stage4)
    assert geometry["geometry_status"] == "valid"
    sensors = sensor_coordinate_table(stage4).set_index("sensor")
    assert sensors.loc["D1", "x_long_mm"] == 75.0
    assert sensors.loc["D1", "y_trans_mm"] == -20.0
    assert sensors.loc["D2", "y_trans_mm"] == -40.0
    assert sensors.loc["U1", "y_trans_mm"] == 20.0
    assert sensors.loc["U2", "y_trans_mm"] == 40.0
    assert (sensors["z_vertical_mm"] == -5.0).all()


def test_stage4_schedule_has_correct_pass_counts_and_directions():
    experiment, _ = configs()
    events = pd.read_csv(ROOT / "results" / "stage1_final" / "Accepted_Thermal_Layer_Events.csv")
    schedule = build_provisional_source_schedule(events, experiment)
    w1_events = events.loc[events["build_id"] == "W1"].shape[0]
    w2_events = events.loc[events["build_id"] == "W2"].shape[0]
    w3_events = events.loc[events["build_id"] == "W3"].shape[0]
    assert len(schedule) == 2 * w1_events + w2_events + w3_events
    w1 = schedule.loc[schedule["build_id"] == "W1"]
    assert set(w1["direction"]) == {"+x", "-x"}
    assert set(schedule.loc[schedule["build_id"].isin(["W2", "W3"]), "direction"]) == {"+x"}


def test_stage4_apdl_audit_detects_training_blockers():
    experiment, _ = configs()
    audit = audit_legacy_apdl(ROOT / "references" / "WAAM_simulation.lgw", experiment)
    codes = {item["code"] for item in audit["findings"]}
    assert "UNDEFINED_GAUSSIAN_PARAMETERS" in codes
    assert "NO_SPATIAL_EXPORT" in codes
    assert audit["status"] == "requires_revision_before_pinn_fem_generation"


def test_stage4_canonical_fem_axis_mapping():
    raw = pd.DataFrame(
        [{
            "result_set": 1,
            "time_s": 2.0,
            "node_id": 7,
            "x_raw_m": 0.02,
            "y_raw_m": -0.005,
            "z_raw_m": 0.075,
            "temperature_C": 200.0,
        }]
    )
    assert REQUIRED_FEM_COLUMNS.issubset(raw.columns)
    mapped = canonicalize_fem_export(raw).iloc[0]
    assert mapped["x_long_mm"] == 75.0
    assert mapped["y_trans_mm_half"] == 20.0
    assert mapped["z_vertical_mm"] == -5.0
