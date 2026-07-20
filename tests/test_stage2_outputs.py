from __future__ import annotations

import pandas as pd


def test_leave_one_build_out_predictions_cover_all_builds_and_models() -> None:
    predictions = pd.read_csv("results/stage2_final/LOBO_Predictions.csv")
    assert set(predictions["held_out_build"]) == {"W1", "W2", "W3"}
    assert set(predictions["model"]) == {
        "DummyMean",
        "Persistence",
        "RidgeProcess",
        "RidgeCausal",
        "RidgeDeltaCausal",
        "MLPDeltaEnsemble",
    }
    counts = predictions.groupby("model").size()
    assert counts.nunique() == 1


def test_pooled_metrics_are_finite() -> None:
    metrics = pd.read_csv("results/stage2_final/LOBO_Pooled_Metrics.csv")
    assert metrics["mae_C"].notna().all()
    assert metrics["rmse_C"].notna().all()
