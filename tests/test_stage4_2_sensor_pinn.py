from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from waam_thermal.sensor_pinn import (
    EventWindowPINN,
    ModelScales,
    build_event_window_dataset,
    default_paths,
    regression_metrics,
    train_event_window_model,
)

ROOT = Path(__file__).resolve().parents[1]


def test_stage4_2_event_split_withholds_complete_events():
    paths = default_paths(ROOT)
    experiment = json.loads(paths.experiment_config.read_text(encoding="utf-8"))
    config = json.loads(paths.stage4_2_config.read_text(encoding="utf-8"))
    dataset = build_event_window_dataset(paths, experiment, config)
    heldout = set(dataset.loc[dataset["split"].eq("heldout_event"), "event_id"].unique())
    training = set(dataset.loc[dataset["split"].eq("train_event"), "event_id"].unique())
    assert heldout == {5, 10, 15, 20}
    assert heldout.isdisjoint(training)
    assert set(dataset["sensor"]) == {"D1", "D2", "U1", "U2"}


def test_stage4_2_model_has_bounded_inverse_parameters_and_gradients():
    scales = ModelScales(ambient_C=30.0, temperature_scale_C=500.0, y_half_width_m=0.05, substrate_thickness_m=0.01, time_scale_s=500.0)
    model = EventWindowPINN(scales, hidden_width=16, hidden_layers=2)
    y = torch.tensor([[0.02]], requires_grad=True)
    z = torch.tensor([[-0.005]], requires_grad=True)
    t = torch.tensor([[10.0]], requires_grad=True)
    one = torch.ones((1, 1))
    temperature = model(y, z, t, torch.tensor([[100.0]]), torch.tensor([[0.5]]), torch.tensor([[1.2]]), torch.tensor([[2.1]]), one)
    derivative = torch.autograd.grad(temperature, t, torch.ones_like(temperature), create_graph=True)[0]
    alpha, convection, efficiency = model.inverse_parameters()
    assert temperature.shape == (1, 1)
    assert torch.isfinite(derivative).all()
    assert 5.0 <= float(convection.detach()) <= 50.0
    assert 0.30 <= float(efficiency.detach()) <= 0.90
    assert float(alpha.detach()) > 0.0


def test_stage4_2_quick_training_smoke_test():
    paths = default_paths(ROOT)
    experiment = json.loads(paths.experiment_config.read_text(encoding="utf-8"))
    config = json.loads(paths.stage4_2_config.read_text(encoding="utf-8"))
    config["training"]["data_batch_size"] = 32
    config["physics"]["interior_batch_size"] = 16
    config["physics"]["top_boundary_batch_size"] = 8
    config["physics"]["bottom_boundary_batch_size"] = 8
    dataset = build_event_window_dataset(paths, experiment, config)
    result = train_event_window_model(dataset, config, use_physics=True, seed=7, epochs_override=1)
    assert len(result.history) >= 1
    assert np.isfinite(result.holdout_metrics["mae_C"])
    assert result.predictions["predicted_temperature_C"].notna().all()


def test_regression_metrics_perfect_prediction():
    values = np.array([1.0, 2.0, 3.0])
    metrics = regression_metrics(values, values)
    assert metrics["mae_C"] == 0.0
    assert metrics["rmse_C"] == 0.0
    assert metrics["r2"] == 1.0
