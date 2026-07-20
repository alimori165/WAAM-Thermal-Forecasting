from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import torch

from waam_thermal.fewshot_pinn import (
    FewShotBuildAdapter,
    chronological_calibration_split,
    default_paths,
    load_stage4_3_base_model,
)
from waam_thermal.multibuild_pinn import build_multibuild_event_window_dataset, default_paths as multibuild_paths

ROOT = Path(__file__).resolve().parents[1]


def _dataset() -> pd.DataFrame:
    paths = multibuild_paths(ROOT)
    experiment = json.loads(paths.experiment_config.read_text(encoding="utf-8"))
    config = json.loads(paths.stage4_3_config.read_text(encoding="utf-8"))
    return build_multibuild_event_window_dataset(paths, experiment, config)


def test_fewshot_split_is_strictly_chronological() -> None:
    data = _dataset()
    calibration, test, calibration_events, test_events = chronological_calibration_split(data, "W2", 5)
    assert calibration_events == sorted(calibration_events)
    assert test_events == sorted(test_events)
    assert max(calibration_events) < min(test_events)
    assert set(calibration["global_event_id"]) == set(calibration_events)
    assert set(test["global_event_id"]) == set(test_events)


def test_fewshot_split_never_uses_future_rows() -> None:
    data = _dataset()
    calibration, test, _, _ = chronological_calibration_split(data, "W3", 8)
    assert set(calibration.index).isdisjoint(set(test.index))
    assert calibration["absolute_time_s"].notna().all()
    assert test["absolute_time_s"].notna().all()


def test_adapter_initial_state_is_identity() -> None:
    paths = default_paths(ROOT)
    base = load_stage4_3_base_model(paths, "W1", torch.device("cpu"))
    config = json.loads(paths.stage4_4_config.read_text(encoding="utf-8"))
    adapter = FewShotBuildAdapter(base, config)
    values = adapter.adapter_parameters_physical()
    assert torch.isclose(values["event_delta_gain"], torch.tensor(1.0))
    assert torch.isclose(values["temperature_bias_C"], torch.tensor(0.0))
    assert torch.isclose(values["side_asymmetry_C"], torch.tensor(0.0))
    assert torch.isclose(values["layer_progress_slope_C"], torch.tensor(0.0))
    assert torch.isclose(values["trigger_time_shift_s"], torch.tensor(0.0))


def test_adapter_has_only_five_trainable_parameters() -> None:
    paths = default_paths(ROOT)
    base = load_stage4_3_base_model(paths, "W2", torch.device("cpu"))
    config = json.loads(paths.stage4_4_config.read_text(encoding="utf-8"))
    adapter = FewShotBuildAdapter(base, config)
    trainable = [parameter for parameter in adapter.parameters() if parameter.requires_grad]
    assert sum(parameter.numel() for parameter in trainable) == 5
