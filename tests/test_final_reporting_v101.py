from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


def test_primary_model_improves_mae_for_each_heldout_build() -> None:
    comparison = pd.read_csv("results/final_validation/Primary_Model_Build_Comparison.csv")
    assert set(comparison["held_out_build"]) == {"W1", "W2", "W3"}
    assert (comparison["mae_improvement_percent"] > 0.0).all()


def test_single_sensor_event_has_explicit_sensitivity_analysis() -> None:
    audit = pd.read_csv("results/final_validation/Single_Sensor_Event_Audit.csv")
    sensitivity = pd.read_csv("results/final_validation/Single_Sensor_Event_Sensitivity.csv")
    assert len(audit) == 1
    assert int(audit.iloc[0]["sensor_vote_count"]) == 1
    assert set(sensitivity["scenario"]) == {
        "all_audited_rows",
        "exclude_single_vote_current_row",
        "exclude_transitions_touching_single_vote_event",
    }
    primary = sensitivity[sensitivity["model"] == "PhysicsResidualRidgeCausal"].set_index("scenario")
    relative_change = abs(
        primary.loc["exclude_transitions_touching_single_vote_event", "mae_C"]
        / primary.loc["all_audited_rows", "mae_C"]
        - 1.0
    )
    assert relative_change < 0.10


def test_v101_report_states_ablation_and_w3_caveats() -> None:
    report = Path("results/final_validation/Final_Validation_Report.md").read_text(encoding="utf-8")
    summary = json.loads(Path("results/final_validation/Final_Project_Summary.json").read_text())
    assert "dominant gain appears only after the short-term previous-peak trend term" in report
    assert "negative R²" in report
    assert "measurement-definition heterogeneity" in report
    assert summary["version"] == "1.0.1"
    assert summary["single_sensor_audited_event_count"] == 1
