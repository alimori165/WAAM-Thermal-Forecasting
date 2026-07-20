from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from waam_thermal.multibuild_pinn import build_multibuild_event_window_dataset, default_paths


ROOT = Path(__file__).resolve().parents[1]


def test_multibuild_dataset_contains_three_independent_builds() -> None:
    paths = default_paths(ROOT)
    experiment = json.loads(paths.experiment_config.read_text(encoding="utf-8"))
    config = json.loads(paths.stage4_3_config.read_text(encoding="utf-8"))
    dataset = build_multibuild_event_window_dataset(paths, experiment, config)
    assert set(dataset["build_id"]) == {"W1", "W2", "W3"}
    assert dataset.groupby("build_id")["global_event_id"].nunique().to_dict() == {"W1": 28, "W2": 24, "W3": 24}


def test_multibuild_dataset_uses_declared_sensor_geometry() -> None:
    paths = default_paths(ROOT)
    experiment = json.loads(paths.experiment_config.read_text(encoding="utf-8"))
    config = json.loads(paths.stage4_3_config.read_text(encoding="utf-8"))
    dataset = build_multibuild_event_window_dataset(paths, experiment, config)
    coords = dataset.groupby("sensor")[["x_m", "y_m", "z_m"]].first()
    assert coords.loc["D1"].tolist() == [0.075, -0.02, -0.005]
    assert coords.loc["D2"].tolist() == [0.075, -0.04, -0.005]
    assert coords.loc["U1"].tolist() == [0.075, 0.02, -0.005]
    assert coords.loc["U2"].tolist() == [0.075, 0.04, -0.005]


def test_w3_untrusted_channels_are_not_supervised() -> None:
    paths = default_paths(ROOT)
    experiment = json.loads(paths.experiment_config.read_text(encoding="utf-8"))
    config = json.loads(paths.stage4_3_config.read_text(encoding="utf-8"))
    dataset = build_multibuild_event_window_dataset(paths, experiment, config)
    assert dataset.loc[dataset["sample"].eq("W3_220A_S0"), "sensor"].ne("U2").all()
    assert dataset.loc[dataset["sample"].eq("W3_220A_S1"), "sensor"].ne("D1").all()


def test_supervision_weights_are_event_sensor_balanced() -> None:
    paths = default_paths(ROOT)
    experiment = json.loads(paths.experiment_config.read_text(encoding="utf-8"))
    config = json.loads(paths.stage4_3_config.read_text(encoding="utf-8"))
    dataset = build_multibuild_event_window_dataset(paths, experiment, config)
    totals = dataset.groupby(["build_id", "sample", "global_event_id", "sensor"])["supervision_weight"].sum()
    assert totals.max() / totals.min() < 1.000001
