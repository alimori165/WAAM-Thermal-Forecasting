from __future__ import annotations

import json

import numpy as np
import pandas as pd

from waam_thermal.physics_guided import (
    fit_lumped_thermal_memory,
    predict_lumped_thermal_memory,
)


def test_lumped_physics_fit_and_prediction_are_finite() -> None:
    dataset = pd.read_csv("results/stage2_final/Causal_Next_Event_Dataset.csv")
    train = dataset.loc[dataset["build_id"] != "W1"].copy()
    params = fit_lumped_thermal_memory(
        train,
        target_column="target_next_consensus_peak_C",
        ambient_temperature_C=30.0,
        horizon_column="previous_trigger_interval_s",
    )
    prediction = predict_lumped_thermal_memory(train, params, 30.0)
    assert params.tau_s > 0.0
    assert np.isfinite(prediction).all()
    assert len(prediction) == len(train)


def test_stage3_outputs_separate_causal_and_schedule_aware_models() -> None:
    predictions = pd.read_csv("results/stage3_final/LOBO_Physics_Guided_Predictions.csv")
    expected = {
        "Persistence",
        "PhysicsMemoryCausal",
        "PhysicsResidualRidgeCausal",
        "PhysicsMemoryScheduleAware",
        "PhysicsResidualRidgeScheduleAware",
        "PhysicsResidualMLPScheduleAware",
    }
    assert set(predictions["model"]) == expected
    counts = predictions.groupby("model").size()
    assert counts.nunique() == 1


def test_stage3_manifest_does_not_put_future_horizon_in_causal_features() -> None:
    with open("results/stage3_final/Stage3_Feature_and_Assumption_Manifest.json", encoding="utf-8") as handle:
        manifest = json.load(handle)
    assert "forecast_horizon_s" not in manifest["causal_residual_features"]
    assert "forecast_horizon_s" in manifest["schedule_aware_residual_features"]
    assert manifest["not_a_full_pinn"] is True
