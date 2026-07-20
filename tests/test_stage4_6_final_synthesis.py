from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from waam_thermal.final_synthesis import (
    build_evidence_table,
    default_paths,
    paired_event_improvement,
    uncertainty_audit,
)


ROOT = Path(__file__).resolve().parents[1]
PATHS = default_paths(ROOT)


def test_cross_stage_evidence_separates_incompatible_tasks() -> None:
    evidence = build_evidence_table(PATHS, 5)
    assert evidence["comparison_group"].nunique() >= 4
    stage3 = evidence.loc[evidence["model"].eq("PhysicsResidualRidgeCausal")].iloc[0]
    stage42 = evidence.loc[evidence["model"].eq("W2 Sensor-Constrained PINN")].iloc[0]
    assert stage3["comparison_group"] != stage42["comparison_group"]
    assert bool(evidence["directly_comparable_only_within_group"].all())


def test_locked_primary_next_event_model_is_causal_physics_ridge() -> None:
    summary = json.loads((ROOT / "results" / "stage3_final" / "Stage3_Summary.json").read_text())
    assert summary["best_causal_model_by_mae"] == "PhysicsResidualRidgeCausal"
    assert np.isclose(summary["best_causal_mae_C"], 19.234884796230375)


def test_stage45_primary_hybrid_preserves_or_improves_pooled_fallback() -> None:
    summary = json.loads(PATHS.stage4_5_summary.read_text())
    values = summary["primary_pooled_event_balanced_MAE_C"]
    assert values["UncertaintyGatedHybrid"] <= values["CausalBaseline"]
    assert summary["fold_primary_results"]["W2"]["applied_alpha"] == 0.0


def test_hierarchical_bootstrap_is_deterministic_and_not_conclusive() -> None:
    frame = pd.read_csv(PATHS.stage4_5_event_metrics)
    _, first = paired_event_improvement(frame, 5, 1000, 151, 0.95)
    _, second = paired_event_improvement(frame, 5, 1000, 151, 0.95)
    assert first["pooled"]["hierarchical_bootstrap_CI_C"] == second["pooled"]["hierarchical_bootstrap_CI_C"]
    low, high = first["pooled"]["hierarchical_bootstrap_CI_C"]
    assert low < 0.0 < high
    assert first["pooled"]["primary_inference"] == "not_conclusive_at_build_cluster_level"


def test_uncertainty_is_conservative_but_not_sharp() -> None:
    summary = json.loads(
        (ROOT / "results" / "stage4_6_final_synthesis" / "Stage4_6_Final_Summary.json").read_text()
    )
    pooled = summary["uncertainty_audit"]
    by_build = pd.read_csv(
        ROOT / "results" / "stage4_6_final_synthesis" / "Final_Uncertainty_Audit_ByBuild.csv"
    )
    assert pooled["event_balanced_coverage"] > 0.90
    assert pooled["mean_interval_width_C"] > 100.0
    assert pooled["deployment_ready"] is False
    assert by_build.loc[by_build["heldout_build"].eq("W2"), "sharpness_warning"].iloc[0]


def test_uncertainty_audit_accepts_small_synthetic_frame() -> None:
    rows = []
    for build in ("W1", "W2", "W3"):
        for event_id in (1, 2):
            for measured in (100.0, 120.0):
                predicted = measured + 5.0
                rows.append(
                    {
                        "heldout_build": build,
                        "global_event_id": event_id,
                        "calibration_event_count": 5,
                        "model": "UncertaintyGatedHybrid",
                        "temperature_C": measured,
                        "predicted_temperature_C": predicted,
                        "absolute_error_C": abs(predicted - measured),
                        "prediction_lower_C": predicted - 20.0,
                        "prediction_upper_C": predicted + 20.0,
                        "interval_covered": True,
                    }
                )
    by_build, by_event, pooled = uncertainty_audit(pd.DataFrame(rows), 5, 0.90, 30.0)
    assert len(by_build) == 3
    assert len(by_event) == 6
    assert pooled["event_balanced_coverage"] == 1.0
    assert pooled["mean_interval_width_C"] == 40.0


def test_final_geometry_uses_five_mm_thermocouple_depth() -> None:
    config = json.loads((ROOT / "configs" / "experiment.json").read_text())
    sensors = config["experiment"]["sensor_mapping"]
    assert all(np.isclose(float(item["z_mm"]), -5.0) for item in sensors.values())
