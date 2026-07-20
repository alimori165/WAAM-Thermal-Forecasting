from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


def test_declared_sensor_mapping_and_geometry() -> None:
    config = json.loads(Path("configs/experiment.json").read_text())
    mapping = config["experiment"]["sensor_mapping"]
    assert mapping["D1"]["lateral_offset_mm"] == -20.0
    assert mapping["D2"]["lateral_offset_mm"] == -40.0
    assert mapping["U1"]["lateral_offset_mm"] == 20.0
    assert mapping["U2"]["lateral_offset_mm"] == 40.0
    assert config["experiment"]["substrate"] == {
        "material": "St37 steel",
        "length_mm": 150.0,
        "width_mm": 100.0,
        "thickness_mm": 10.0,
    }


def test_failed_and_rejected_files_are_not_in_main_dataset() -> None:
    dataset = pd.read_csv("results/stage2_final/Causal_Next_Event_Dataset.csv")
    assert set(dataset["build_id"]) == {"W1", "W2", "W3"}
    assert not dataset["sample"].str.contains("failed|waam5", case=False, regex=True).any()


def test_w3_cutoff_precedes_sensor_failure() -> None:
    events = pd.read_csv("results/stage1_final/Accepted_Thermal_Layer_Events.csv")
    w3s1 = events[events["sample"] == "W3_220A_S1"]
    assert len(w3s1) == 17
    assert w3s1["trigger_time_s"].max() < 4674.6


def test_final_summary_identifies_primary_causal_model() -> None:
    summary = json.loads(Path("results/final_validation/Final_Project_Summary.json").read_text())
    assert summary["primary_causal_model"] == "PhysicsResidualRidgeCausal"
    assert summary["independent_builds"] == 3
    assert summary["project_status"] == "completed audited proof-of-concept"
