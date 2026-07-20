from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from waam_thermal.hybrid_gate import (
    alpha_grid,
    conformal_half_width,
    gate_decision,
    leave_one_event_out_calibration,
    select_convex_alpha,
)


def synthetic_frame() -> pd.DataFrame:
    rows = []
    for event in range(1, 6):
        for value in range(4):
            measured = 100.0 + 10.0 * event + value
            rows.append(
                {
                    "build_id": "WX",
                    "global_event_id": event,
                    "temperature_C": measured,
                }
            )
    return pd.DataFrame(rows)


def config() -> dict:
    return {
        "residual_blend": {
            "alpha_grid_min": 0.0,
            "alpha_grid_max": 1.0,
            "alpha_grid_step": 0.05,
            "minimum_calibration_events_to_open_gate": 5,
            "minimum_oof_relative_improvement": 0.05,
            "maximum_oof_alpha_iqr": 0.15,
        }
    }


def test_alpha_grid_contains_safe_fallback() -> None:
    grid = alpha_grid(config())
    assert grid[0] == 0.0
    assert grid[-1] == 1.0


def test_convex_alpha_falls_back_when_pinn_is_worse() -> None:
    frame = synthetic_frame()
    measured = frame["temperature_C"].to_numpy()
    baseline = measured + 1.0
    pinn = measured + 20.0
    alpha, _ = select_convex_alpha(frame, baseline, pinn, alpha_grid(config()))
    assert alpha == 0.0


def test_leave_one_event_out_is_complete() -> None:
    frame = synthetic_frame()
    measured = frame["temperature_C"].to_numpy()
    baseline = measured + 10.0
    pinn = measured
    prediction, alphas, detail = leave_one_event_out_calibration(
        frame,
        baseline,
        pinn,
        alpha_grid(config()),
    )
    assert np.isfinite(prediction).all()
    assert len(alphas) == frame["global_event_id"].nunique()
    assert len(detail) == frame["global_event_id"].nunique()


def test_gate_requires_minimum_event_count() -> None:
    frame = synthetic_frame().loc[lambda x: x["global_event_id"].le(3)].copy()
    measured = frame["temperature_C"].to_numpy()
    baseline = measured + 10.0
    oof = measured
    decision = gate_decision(frame, baseline, oof, [1.0, 1.0, 1.0], config())
    assert decision["gate_open"] is False
    assert "insufficient_calibration_events" in decision["gate_reasons"]


def test_conformal_width_is_positive() -> None:
    frame = synthetic_frame()
    measured = frame["temperature_C"].to_numpy()
    prediction = measured + np.linspace(-3.0, 3.0, len(frame))
    width = conformal_half_width(frame, prediction, 0.9, 5.0)
    assert width >= 5.0
