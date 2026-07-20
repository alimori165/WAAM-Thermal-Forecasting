from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn

from .materials import thermal_conductivity, thermal_diffusivity


@dataclass(frozen=True)
class SensorPINNPaths:
    root: Path
    experiment_config: Path
    stage4_2_config: Path
    events_csv: Path
    cleaned_csv: Path
    output_dir: Path


@dataclass(frozen=True)
class ModelScales:
    ambient_C: float
    temperature_scale_C: float
    y_half_width_m: float
    substrate_thickness_m: float
    time_scale_s: float


@dataclass
class TrainingResult:
    model: "EventWindowPINN"
    history: pd.DataFrame
    train_metrics: dict[str, float]
    holdout_metrics: dict[str, float]
    fitted_parameters: dict[str, float]
    predictions: pd.DataFrame
    physics_diagnostics: dict[str, float]


def default_paths(root: str | Path) -> SensorPINNPaths:
    root_path = Path(root).resolve()
    return SensorPINNPaths(
        root=root_path,
        experiment_config=root_path / "configs" / "experiment.json",
        stage4_2_config=root_path / "configs" / "pinn_stage4_2.json",
        events_csv=root_path / "results" / "stage1_final" / "Accepted_Thermal_Layer_Events.csv",
        cleaned_csv=root_path / "results" / "stage1_final" / "W2_180A_S0_cleaned_channels.csv",
        output_dir=root_path / "results" / "stage4_2_sensor_pinn",
    )


def _load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def set_deterministic_seed(seed: int, threads: int = 2) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(max(1, int(threads)))


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    truth = np.asarray(y_true, dtype=float)
    pred = np.asarray(y_pred, dtype=float)
    error = pred - truth
    mae = float(np.mean(np.abs(error)))
    rmse = float(np.sqrt(np.mean(np.square(error))))
    bias = float(np.mean(error))
    denominator = float(np.sum(np.square(truth - np.mean(truth))))
    r2 = float(1.0 - np.sum(np.square(error)) / denominator) if denominator > 0.0 else float("nan")
    return {"n": int(len(truth)), "mae_C": mae, "rmse_C": rmse, "bias_C": bias, "r2": r2}


def _nearest_indices(sorted_time: np.ndarray, requested: np.ndarray) -> np.ndarray:
    right = np.searchsorted(sorted_time, requested, side="left")
    right = np.clip(right, 0, len(sorted_time) - 1)
    left = np.clip(right - 1, 0, len(sorted_time) - 1)
    choose_left = np.abs(sorted_time[left] - requested) <= np.abs(sorted_time[right] - requested)
    return np.where(choose_left, left, right)


def build_event_window_dataset(
    paths: SensorPINNPaths,
    experiment: dict[str, Any],
    config: dict[str, Any],
) -> pd.DataFrame:
    """Build an audited event-window temperature dataset for the clean W2 build.

    Stage 4.2 intentionally starts with W2 because it is a single uninterrupted build,
    has four usable thermocouples, and avoids the W1 double-pass ambiguity and the W3
    sensor-composition changes. Entire thermal events are held out, not random rows.
    """

    sample_key = str(config["baseline_build"]["sample_key"])
    events = pd.read_csv(paths.events_csv)
    events = events.loc[events["sample"].eq(sample_key)].sort_values("event_id").reset_index(drop=True)
    if events.empty:
        raise ValueError(f"No accepted events found for {sample_key}.")

    cleaned = pd.read_csv(paths.cleaned_csv)
    time_axis = pd.to_numeric(cleaned["time_s"], errors="coerce").to_numpy(dtype=float)
    if not np.all(np.diff(time_axis) > 0):
        raise ValueError("Cleaned time axis must be strictly increasing.")

    sample_spec = experiment["samples"][sample_key]
    sensor_mapping = experiment["experiment"]["sensor_mapping"]
    channel_weights = sample_spec["channel_weight_overrides"]

    coarse_step = float(config["dataset"]["coarse_step_s"])
    dense_step = float(config["dataset"]["dense_step_s"])
    dense_pre = float(config["dataset"]["dense_pre_trigger_s"])
    dense_post = float(config["dataset"]["dense_post_trigger_s"])
    baseline_window = float(config["dataset"]["baseline_window_s"])

    rows: list[dict[str, Any]] = []
    event_count = len(events)
    for event_position, event in events.iterrows():
        event_id = int(event["event_id"])
        event_start = float(event["start_time_s"])
        event_end = float(event["end_time_s"])
        trigger = float(event["trigger_time_s"])
        peak = float(event["peak_time_s"])
        duration = max(event_end - event_start, coarse_step)

        coarse_times = np.arange(event_start, event_end + 0.5 * coarse_step, coarse_step)
        dense_start = max(event_start, trigger - dense_pre)
        dense_end = min(event_end, trigger + dense_post)
        dense_times = np.arange(dense_start, dense_end + 0.5 * dense_step, dense_step)
        requested_times = np.unique(np.concatenate([coarse_times, dense_times, [event_start, trigger, peak, event_end]]))
        indices = _nearest_indices(time_axis, requested_times)
        indices = np.unique(indices)

        pre_mask = (time_axis >= max(event_start, trigger - baseline_window)) & (time_axis < trigger)
        for channel, mapping in sensor_mapping.items():
            if float(channel_weights.get(channel, 0.0)) <= 0.0:
                continue
            if channel not in cleaned.columns:
                continue
            channel_values = pd.to_numeric(cleaned[channel], errors="coerce").to_numpy(dtype=float)
            finite_pre = channel_values[pre_mask & np.isfinite(channel_values)]
            if finite_pre.size:
                baseline_C = float(np.median(finite_pre))
            else:
                first_valid = channel_values[indices]
                first_valid = first_valid[np.isfinite(first_valid)]
                baseline_C = float(first_valid[0]) if first_valid.size else float("nan")

            for index in indices:
                temperature = channel_values[index]
                if not np.isfinite(temperature):
                    continue
                absolute_time = float(time_axis[index])
                rows.append(
                    {
                        "build_id": str(event["build_id"]),
                        "physical_sample": str(event["physical_sample"]),
                        "sample": sample_key,
                        "sequence_id": str(event["sequence_id"]),
                        "event_id": event_id,
                        "global_event_id": int(event["global_event_id"]),
                        "sensor": channel,
                        "sensor_side": str(mapping["side"]),
                        "sensor_role": str(mapping["role"]),
                        "x_m": float(mapping["x_mm"]) / 1000.0,
                        "y_m": float(mapping["lateral_offset_mm"]) / 1000.0,
                        "z_m": float(mapping["z_mm"]) / 1000.0,
                        "absolute_time_s": absolute_time,
                        "time_relative_trigger_s": absolute_time - trigger,
                        "event_start_relative_s": event_start - trigger,
                        "event_end_relative_s": event_end - trigger,
                        "event_duration_s": duration,
                        "peak_relative_s": peak - trigger,
                        "baseline_C": baseline_C,
                        "temperature_C": float(temperature),
                        "layer_progress": float((event_position + 1) / event_count),
                        "current_A": float(sample_spec["current_A"]),
                        "voltage_V": float(sample_spec["voltage_V"]),
                        "travel_speed_mm_s": float(sample_spec["travel_speed_mm_s"]),
                        "heat_input_kJ_mm": float(sample_spec["heat_input_kJ_mm"]),
                        "passes_per_layer": float(sample_spec["passes_per_layer"]),
                        "pass_duration_s": float(experiment["experiment"]["wall"]["deposition_length_mm"])
                        / float(sample_spec["travel_speed_mm_s"]),
                        "sensor_model_weight": float(channel_weights[channel]),
                    }
                )

    frame = pd.DataFrame(rows)
    if frame.empty:
        raise ValueError("Event-window dataset is empty.")

    heldout_events = {int(x) for x in config["validation"]["heldout_event_ids"]}
    frame["split"] = np.where(frame["event_id"].isin(heldout_events), "heldout_event", "train_event")
    frame["validation_unit"] = "entire thermal event"
    return frame.sort_values(["event_id", "sensor", "absolute_time_s"]).reset_index(drop=True)


class EventWindowPINN(nn.Module):
    """Sensor-constrained 2D inverse PINN for a transverse-depth event window.

    The network reconstructs T(y,z,t | process/event state). Physics is imposed in the
    substrate cross-section with a top Gaussian heat-flux boundary. The model is an
    experimentally anchored cross-sectional reconstruction, not a validated full 3D field.
    """

    def __init__(self, scales: ModelScales, hidden_width: int = 64, hidden_layers: int = 4):
        super().__init__()
        self.scales = scales
        layers: list[nn.Module] = []
        input_width = 8
        width = input_width
        for _ in range(hidden_layers):
            linear = nn.Linear(width, hidden_width)
            nn.init.xavier_normal_(linear.weight)
            nn.init.zeros_(linear.bias)
            layers.extend([linear, nn.Tanh()])
            width = hidden_width
        output = nn.Linear(width, 1)
        nn.init.xavier_normal_(output.weight)
        nn.init.zeros_(output.bias)
        layers.append(output)
        self.network = nn.Sequential(*layers)

        # Bounded inverse parameters. Priors come from the APDL/property audit.
        self.raw_alpha = nn.Parameter(torch.tensor(0.0))
        self.raw_h = nn.Parameter(torch.tensor(-1.0))
        self.raw_efficiency = nn.Parameter(torch.tensor(0.0))

    def inverse_parameters(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        alpha_prior = float(thermal_diffusivity(200.0))
        alpha = alpha_prior * torch.exp(0.5 * torch.tanh(self.raw_alpha))
        convection = 5.0 + 45.0 * torch.sigmoid(self.raw_h)
        efficiency = 0.30 + 0.60 * torch.sigmoid(self.raw_efficiency)
        return alpha, convection, efficiency

    def forward(
        self,
        y_m: torch.Tensor,
        z_m: torch.Tensor,
        time_relative_s: torch.Tensor,
        baseline_C: torch.Tensor,
        layer_progress: torch.Tensor,
        heat_input_kJ_mm: torch.Tensor,
        travel_speed_mm_s: torch.Tensor,
        passes_per_layer: torch.Tensor,
    ) -> torch.Tensor:
        y_scaled = y_m / self.scales.y_half_width_m
        z_scaled = 2.0 * (z_m + self.scales.substrate_thickness_m) / self.scales.substrate_thickness_m - 1.0
        time_scaled = time_relative_s / self.scales.time_scale_s
        baseline_scaled = (baseline_C - self.scales.ambient_C) / 300.0
        heat_scaled = heat_input_kJ_mm / 1.8
        speed_scaled = travel_speed_mm_s / 3.4

        pass_duration_s = 150.0 / torch.clamp(travel_speed_mm_s, min=0.1)
        pulse_1 = torch.exp(-0.5 * torch.square(time_relative_s / 18.0))
        pulse_2 = (passes_per_layer - 1.0) * torch.exp(
            -0.5 * torch.square((time_relative_s - pass_duration_s) / 18.0)
        )
        memory_1 = torch.where(
            time_relative_s >= 0.0,
            torch.exp(-time_relative_s / 300.0),
            torch.zeros_like(time_relative_s),
        )
        memory_2 = (passes_per_layer - 1.0) * torch.where(
            time_relative_s >= pass_duration_s,
            torch.exp(-(time_relative_s - pass_duration_s) / 300.0),
            torch.zeros_like(time_relative_s),
        )
        schedule_feature = pulse_1 + pulse_2 + 0.3 * (memory_1 + memory_2)

        inputs = torch.cat(
            [
                y_scaled,
                z_scaled,
                time_scaled,
                baseline_scaled,
                layer_progress,
                heat_scaled,
                speed_scaled,
                schedule_feature,
            ],
            dim=1,
        )
        normalized_temperature = self.network(inputs)
        return self.scales.ambient_C + self.scales.temperature_scale_C * normalized_temperature


def _autograd(output: torch.Tensor, variable: torch.Tensor) -> torch.Tensor:
    return torch.autograd.grad(
        output,
        variable,
        grad_outputs=torch.ones_like(output),
        create_graph=True,
        retain_graph=True,
    )[0]


def frame_to_tensor(frame: pd.DataFrame, device: torch.device) -> torch.Tensor:
    columns = [
        "y_m",
        "z_m",
        "time_relative_trigger_s",
        "baseline_C",
        "layer_progress",
        "heat_input_kJ_mm",
        "travel_speed_mm_s",
        "passes_per_layer",
        "temperature_C",
        "event_duration_s",
    ]
    return torch.as_tensor(frame[columns].to_numpy(dtype=np.float32), dtype=torch.float32, device=device)


def _sample_event_conditions(train_tensor: torch.Tensor, count: int) -> torch.Tensor:
    indices = torch.randint(0, len(train_tensor), (count,), device=train_tensor.device)
    return train_tensor[indices]


def _sample_time(condition_rows: torch.Tensor, upper_cap_s: float) -> torch.Tensor:
    lower = torch.full((len(condition_rows), 1), -20.0, device=condition_rows.device)
    upper = torch.minimum(
        condition_rows[:, 9:10],
        torch.full((len(condition_rows), 1), float(upper_cap_s), device=condition_rows.device),
    )
    return (lower + torch.rand_like(lower) * torch.clamp(upper - lower, min=1.0)).requires_grad_(True)


def physics_losses(
    model: EventWindowPINN,
    train_tensor: torch.Tensor,
    config: dict[str, Any],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
    physics_cfg = config["physics"]
    interior_count = int(physics_cfg["interior_batch_size"])
    top_count = int(physics_cfg["top_boundary_batch_size"])
    bottom_count = int(physics_cfg["bottom_boundary_batch_size"])

    condition = _sample_event_conditions(train_tensor, interior_count)
    y = (torch.rand(interior_count, 1, device=train_tensor.device) * 0.10 - 0.05).requires_grad_(True)
    z = (torch.rand(interior_count, 1, device=train_tensor.device) * 0.01 - 0.01).requires_grad_(True)
    t = _sample_time(condition, float(physics_cfg["interior_time_cap_s"]))
    baseline, layer, heat, speed, passes = [condition[:, i : i + 1] for i in (3, 4, 5, 6, 7)]
    temperature = model(y, z, t, baseline, layer, heat, speed, passes)
    dT_dt = _autograd(temperature, t)
    dT_dy = _autograd(temperature, y)
    d2T_dy2 = _autograd(dT_dy, y)
    dT_dz = _autograd(temperature, z)
    d2T_dz2 = _autograd(dT_dz, z)
    alpha, convection, efficiency = model.inverse_parameters()
    pde_residual = (dT_dt - alpha * (d2T_dy2 + d2T_dz2)) / float(physics_cfg["pde_residual_scale_K_s"])
    pde_loss = torch.mean(torch.square(pde_residual))

    condition_top = _sample_event_conditions(train_tensor, top_count)
    y_top = (torch.rand(top_count, 1, device=train_tensor.device) * 0.10 - 0.05).requires_grad_(True)
    z_top = torch.zeros(top_count, 1, device=train_tensor.device, requires_grad=True)
    t_top = _sample_time(condition_top, float(physics_cfg["top_time_cap_s"]))
    base_top, layer_top, heat_top, speed_top, passes_top = [
        condition_top[:, i : i + 1] for i in (3, 4, 5, 6, 7)
    ]
    top_temperature = model(y_top, z_top, t_top, base_top, layer_top, heat_top, speed_top, passes_top)
    top_gradient = _autograd(top_temperature, z_top)
    pass_duration = 150.0 / torch.clamp(speed_top, min=0.1)
    pulse = torch.exp(-0.5 * torch.square(t_top / 18.0)) + (passes_top - 1.0) * torch.exp(
        -0.5 * torch.square((t_top - pass_duration) / 18.0)
    )
    power_W = heat_top * 1000.0 * speed_top
    sigma_y_m = float(physics_cfg["source_sigma_y_mm"]) / 1000.0
    heat_flux = (
        efficiency
        * power_W
        / (2.0 * math.pi * sigma_y_m**2)
        * torch.exp(-0.5 * torch.square(y_top / sigma_y_m))
        * pulse
    )
    conductivity = float(thermal_conductivity(200.0))
    emissivity = float(physics_cfg["emissivity"])
    stefan_boltzmann = 5.670374419e-8
    ambient_K = model.scales.ambient_C + 273.15
    radiation = emissivity * stefan_boltzmann * (
        torch.pow(top_temperature + 273.15, 4) - ambient_K**4
    )
    top_residual = (
        -conductivity * top_gradient
        - (convection * (top_temperature - model.scales.ambient_C) + radiation - heat_flux)
    ) / float(physics_cfg["top_flux_scale_W_m2"])
    top_loss = torch.mean(torch.square(top_residual))

    condition_bottom = _sample_event_conditions(train_tensor, bottom_count)
    y_bottom = (torch.rand(bottom_count, 1, device=train_tensor.device) * 0.10 - 0.05).requires_grad_(True)
    z_bottom = torch.full((bottom_count, 1), -0.01, device=train_tensor.device, requires_grad=True)
    t_bottom = _sample_time(condition_bottom, float(physics_cfg["bottom_time_cap_s"]))
    base_bottom, layer_bottom, heat_bottom, speed_bottom, passes_bottom = [
        condition_bottom[:, i : i + 1] for i in (3, 4, 5, 6, 7)
    ]
    bottom_temperature = model(
        y_bottom,
        z_bottom,
        t_bottom,
        base_bottom,
        layer_bottom,
        heat_bottom,
        speed_bottom,
        passes_bottom,
    )
    bottom_gradient = _autograd(bottom_temperature, z_bottom)
    bottom_residual = (
        conductivity * bottom_gradient
        - convection * (bottom_temperature - model.scales.ambient_C)
    ) / float(physics_cfg["bottom_flux_scale_W_m2"])
    bottom_loss = torch.mean(torch.square(bottom_residual))

    alpha_prior = float(thermal_diffusivity(200.0))
    prior_loss = (
        torch.square(torch.log(alpha / alpha_prior))
        + torch.square((convection - float(physics_cfg["convection_prior_W_m2K"])) / 20.0)
        + torch.square((efficiency - float(physics_cfg["efficiency_prior"])) / 0.30)
    )
    parameters = {"alpha": alpha, "convection": convection, "efficiency": efficiency}
    return pde_loss, top_loss, bottom_loss, prior_loss, parameters


def _predict(model: EventWindowPINN, frame: pd.DataFrame, device: torch.device, batch_size: int = 4096) -> np.ndarray:
    model.eval()
    values: list[np.ndarray] = []
    tensor = frame_to_tensor(frame, device)
    with torch.no_grad():
        for start in range(0, len(tensor), batch_size):
            batch = tensor[start : start + batch_size]
            prediction = model(*[batch[:, i : i + 1] for i in range(8)])
            values.append(prediction.squeeze(1).cpu().numpy())
    return np.concatenate(values) if values else np.array([], dtype=float)


def train_event_window_model(
    dataset: pd.DataFrame,
    config: dict[str, Any],
    use_physics: bool,
    seed: int,
    epochs_override: int | None = None,
    initial_state_dict: dict[str, torch.Tensor] | None = None,
    learning_rate_override: float | None = None,
) -> TrainingResult:
    train_frame = dataset.loc[dataset["split"].eq("train_event")].reset_index(drop=True)
    holdout_frame = dataset.loc[dataset["split"].eq("heldout_event")].reset_index(drop=True)
    if train_frame.empty or holdout_frame.empty:
        raise ValueError("Both train-event and heldout-event rows are required.")

    training_cfg = config["training"]
    set_deterministic_seed(seed, int(training_cfg["cpu_threads"]))
    device_name = str(training_cfg.get("device", "cpu"))
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_name)

    scales = ModelScales(
        ambient_C=float(config["model"]["ambient_C"]),
        temperature_scale_C=float(config["model"]["temperature_scale_C"]),
        y_half_width_m=0.05,
        substrate_thickness_m=0.01,
        time_scale_s=float(config["model"]["time_scale_s"]),
    )
    model = EventWindowPINN(
        scales=scales,
        hidden_width=int(config["model"]["hidden_width"]),
        hidden_layers=int(config["model"]["hidden_layers"]),
    ).to(device)
    if initial_state_dict is not None:
        model.load_state_dict(initial_state_dict)
    learning_rate = float(learning_rate_override if learning_rate_override is not None else training_cfg["learning_rate"])
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    train_tensor = frame_to_tensor(train_frame, device)
    epochs = int(epochs_override if epochs_override is not None else training_cfg["epochs"])
    batch_size = int(training_cfg["data_batch_size"])
    history_rows: list[dict[str, float]] = []

    for epoch in range(epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        indices = torch.randint(0, len(train_tensor), (batch_size,), device=device)
        batch = train_tensor[indices]
        prediction = model(*[batch[:, i : i + 1] for i in range(8)])
        target = batch[:, 8:9]
        data_loss = torch.mean(torch.square((prediction - target) / scales.temperature_scale_C))

        pde_loss = torch.zeros((), device=device)
        top_loss = torch.zeros((), device=device)
        bottom_loss = torch.zeros((), device=device)
        prior_loss = torch.zeros((), device=device)
        parameters = {
            "alpha": torch.tensor(float(thermal_diffusivity(200.0)), device=device),
            "convection": torch.tensor(float(config["physics"]["convection_prior_W_m2K"]), device=device),
            "efficiency": torch.tensor(float(config["physics"]["efficiency_prior"]), device=device),
        }
        total_loss = data_loss
        if use_physics:
            pde_loss, top_loss, bottom_loss, prior_loss, parameters = physics_losses(model, train_tensor, config)
            ramp_epochs = max(1, int(training_cfg["physics_ramp_epochs"]))
            ramp = min(1.0, epoch / ramp_epochs)
            weights = config["loss_weights"]
            total_loss = data_loss + ramp * (
                float(weights["pde"]) * pde_loss
                + float(weights["top_boundary"]) * top_loss
                + float(weights["bottom_boundary"]) * bottom_loss
                + float(weights["inverse_parameter_prior"]) * prior_loss
            )

        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), float(training_cfg["gradient_clip_norm"]))
        optimizer.step()

        if epoch % int(training_cfg["history_interval_epochs"]) == 0 or epoch == epochs:
            history_rows.append(
                {
                    "epoch": epoch,
                    "total_loss": float(total_loss.detach().cpu()),
                    "data_loss": float(data_loss.detach().cpu()),
                    "pde_loss": float(pde_loss.detach().cpu()),
                    "top_boundary_loss": float(top_loss.detach().cpu()),
                    "bottom_boundary_loss": float(bottom_loss.detach().cpu()),
                    "prior_loss": float(prior_loss.detach().cpu()),
                    "effective_diffusivity_m2_s": float(parameters["alpha"].detach().cpu()),
                    "convection_W_m2K": float(parameters["convection"].detach().cpu()),
                    "effective_arc_efficiency": float(parameters["efficiency"].detach().cpu()),
                }
            )

    train_prediction = _predict(model, train_frame, device)
    holdout_prediction = _predict(model, holdout_frame, device)
    train_metrics = regression_metrics(train_frame["temperature_C"].to_numpy(), train_prediction)
    holdout_metrics = regression_metrics(holdout_frame["temperature_C"].to_numpy(), holdout_prediction)

    predictions = pd.concat(
        [
            train_frame.assign(predicted_temperature_C=train_prediction),
            holdout_frame.assign(predicted_temperature_C=holdout_prediction),
        ],
        ignore_index=True,
    )
    predictions["residual_C"] = predictions["predicted_temperature_C"] - predictions["temperature_C"]
    predictions["absolute_error_C"] = predictions["residual_C"].abs()
    predictions["model"] = "SensorConstrainedEventPINN" if use_physics else "DataOnlyEventNetwork"

    alpha, convection, efficiency = model.inverse_parameters()
    fitted_parameters = {
        "effective_diffusivity_m2_s": float(alpha.detach().cpu()),
        "APDL_prior_diffusivity_at_200C_m2_s": float(thermal_diffusivity(200.0)),
        "convection_W_m2K": float(convection.detach().cpu()),
        "effective_arc_efficiency": float(efficiency.detach().cpu()),
    }

    physics_diagnostics = evaluate_physics_residual(model, train_tensor, config, seed + 1000) if use_physics else {
        "pde_residual_rms_scaled": float("nan"),
        "top_boundary_residual_rms_scaled": float("nan"),
        "bottom_boundary_residual_rms_scaled": float("nan"),
    }
    return TrainingResult(
        model=model,
        history=pd.DataFrame(history_rows),
        train_metrics=train_metrics,
        holdout_metrics=holdout_metrics,
        fitted_parameters=fitted_parameters,
        predictions=predictions,
        physics_diagnostics=physics_diagnostics,
    )


def evaluate_physics_residual(
    model: EventWindowPINN,
    train_tensor: torch.Tensor,
    config: dict[str, Any],
    seed: int,
) -> dict[str, float]:
    set_deterministic_seed(seed, int(config["training"]["cpu_threads"]))
    model.train()  # autograd derivatives are required; no dropout/batchnorm is present.
    with torch.enable_grad():
        pde_loss, top_loss, bottom_loss, _, _ = physics_losses(model, train_tensor, config)
    model.eval()
    return {
        "pde_residual_rms_scaled": float(torch.sqrt(pde_loss).detach().cpu()),
        "top_boundary_residual_rms_scaled": float(torch.sqrt(top_loss).detach().cpu()),
        "bottom_boundary_residual_rms_scaled": float(torch.sqrt(bottom_loss).detach().cpu()),
    }


def sensor_metrics(predictions: pd.DataFrame, split: str = "heldout_event") -> pd.DataFrame:
    subset = predictions.loc[predictions["split"].eq(split)]
    rows: list[dict[str, Any]] = []
    for sensor, frame in subset.groupby("sensor", sort=True):
        row = {"sensor": sensor, "split": split}
        row.update(regression_metrics(frame["temperature_C"].to_numpy(), frame["predicted_temperature_C"].to_numpy()))
        rows.append(row)
    return pd.DataFrame(rows)


def event_metrics(predictions: pd.DataFrame, split: str = "heldout_event") -> pd.DataFrame:
    subset = predictions.loc[predictions["split"].eq(split)]
    rows: list[dict[str, Any]] = []
    for event_id, frame in subset.groupby("event_id", sort=True):
        row = {"event_id": int(event_id), "split": split}
        row.update(regression_metrics(frame["temperature_C"].to_numpy(), frame["predicted_temperature_C"].to_numpy()))
        rows.append(row)
    return pd.DataFrame(rows)


def save_prediction_plot(predictions: pd.DataFrame, output_path: Path) -> None:
    subset = predictions.loc[predictions["split"].eq("heldout_event")].copy()
    figure, axes = plt.subplots(2, 2, figsize=(13, 8), sharex=False, sharey=True)
    for axis, (event_id, event_frame) in zip(axes.ravel(), subset.groupby("event_id", sort=True)):
        for sensor, sensor_frame in event_frame.groupby("sensor", sort=True):
            sensor_frame = sensor_frame.sort_values("time_relative_trigger_s")
            axis.plot(sensor_frame["time_relative_trigger_s"], sensor_frame["temperature_C"], linewidth=1.5, label=f"{sensor} measured")
            axis.plot(sensor_frame["time_relative_trigger_s"], sensor_frame["predicted_temperature_C"], linestyle="--", linewidth=1.3, label=f"{sensor} PINN")
        axis.axvline(0.0, linewidth=1.0, linestyle=":")
        axis.set_title(f"Held-out thermal event {int(event_id)}")
        axis.set_xlabel("Time relative to audited trigger (s)")
        axis.set_ylabel("Temperature (°C)")
        axis.grid(alpha=0.2)
    handles, labels = axes.ravel()[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="upper center", ncol=4, fontsize=8)
    figure.suptitle("Stage 4.2 sensor-constrained PINN — held-out whole-event reconstruction", y=1.02)
    figure.tight_layout()
    figure.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(figure)


def save_parity_plot(comparison_predictions: pd.DataFrame, output_path: Path) -> None:
    subset = comparison_predictions.loc[comparison_predictions["split"].eq("heldout_event")]
    figure, axis = plt.subplots(figsize=(7, 6))
    for model_name, frame in subset.groupby("model", sort=True):
        axis.scatter(frame["temperature_C"], frame["predicted_temperature_C"], s=13, alpha=0.45, label=model_name)
    lo = float(min(subset["temperature_C"].min(), subset["predicted_temperature_C"].min()))
    hi = float(max(subset["temperature_C"].max(), subset["predicted_temperature_C"].max()))
    axis.plot([lo, hi], [lo, hi], linestyle="--", linewidth=1.2, label="Ideal")
    axis.set_xlabel("Measured temperature (°C)")
    axis.set_ylabel("Predicted temperature (°C)")
    axis.set_title("Held-out whole-event predictions")
    axis.grid(alpha=0.2)
    axis.legend()
    figure.tight_layout()
    figure.savefig(output_path, dpi=220)
    plt.close(figure)


def save_training_history(history: pd.DataFrame, output_path: Path) -> None:
    figure, axis = plt.subplots(figsize=(8, 5))
    for column in ("data_loss", "pde_loss", "top_boundary_loss", "bottom_boundary_loss"):
        if column in history:
            axis.plot(history["epoch"], history[column].clip(lower=1e-10), label=column)
    axis.set_yscale("log")
    axis.set_xlabel("Epoch")
    axis.set_ylabel("Loss")
    axis.set_title("Stage 4.2 PINN training history")
    axis.grid(alpha=0.2)
    axis.legend()
    figure.tight_layout()
    figure.savefig(output_path, dpi=220)
    plt.close(figure)


def reconstruct_field_snapshot(
    model: EventWindowPINN,
    condition_row: pd.Series,
    relative_times_s: Iterable[float],
    output_dir: Path,
    device: torch.device,
) -> pd.DataFrame:
    y_grid = np.linspace(-0.05, 0.05, 121)
    z_grid = np.linspace(-0.01, 0.0, 51)
    yy, zz = np.meshgrid(y_grid, z_grid)
    rows: list[pd.DataFrame] = []
    for relative_time in relative_times_s:
        count = yy.size
        field = pd.DataFrame(
            {
                "y_m": yy.ravel(),
                "z_m": zz.ravel(),
                "time_relative_trigger_s": float(relative_time),
                "baseline_C": float(condition_row["baseline_C"]),
                "layer_progress": float(condition_row["layer_progress"]),
                "heat_input_kJ_mm": float(condition_row["heat_input_kJ_mm"]),
                "travel_speed_mm_s": float(condition_row["travel_speed_mm_s"]),
                "passes_per_layer": float(condition_row["passes_per_layer"]),
                "temperature_C": np.nan,
                "event_duration_s": float(condition_row["event_duration_s"]),
            }
        )
        prediction = _predict(model, field, device)
        field["predicted_temperature_C"] = prediction
        field["event_id"] = int(condition_row["event_id"])
        rows.append(field)

        figure, axis = plt.subplots(figsize=(8, 4.5))
        contour = axis.contourf(yy * 1000.0, zz * 1000.0, prediction.reshape(zz.shape), levels=30)
        figure.colorbar(contour, ax=axis, label="PINN reconstructed temperature (°C)")
        axis.scatter([-20, -40, 20, 40], [-5, -5, -5, -5], marker="x", s=55, label="Thermocouples")
        axis.set_xlabel("Transverse coordinate y (mm)")
        axis.set_ylabel("Depth z (mm)")
        axis.set_title(f"Event {int(condition_row['event_id'])}, t = {relative_time:.0f} s")
        axis.legend(loc="lower right")
        figure.tight_layout()
        figure.savefig(output_dir / f"PINN_Field_Event{int(condition_row['event_id']):02d}_t{int(relative_time):+04d}s.png", dpi=220)
        plt.close(figure)
    return pd.concat(rows, ignore_index=True)


def run_stage4_2(root: str | Path, epochs_override: int | None = None) -> dict[str, Any]:
    paths = default_paths(root)
    paths.output_dir.mkdir(parents=True, exist_ok=True)
    experiment = _load_json(paths.experiment_config)
    config = _load_json(paths.stage4_2_config)

    dataset = build_event_window_dataset(paths, experiment, config)
    dataset.to_csv(paths.output_dir / "W2_Event_Window_Dataset.csv", index=False)

    seed = int(config["training"]["seed"])
    data_only = train_event_window_model(dataset, config, use_physics=False, seed=seed, epochs_override=epochs_override)
    pinn_epochs = epochs_override if epochs_override is not None else int(config["training"]["physics_finetune_epochs"])
    pinn = train_event_window_model(
        dataset,
        config,
        use_physics=True,
        seed=seed,
        epochs_override=pinn_epochs,
        initial_state_dict={key: value.detach().clone() for key, value in data_only.model.state_dict().items()},
        learning_rate_override=float(config["training"]["physics_finetune_learning_rate"]),
    )

    data_only.history.to_csv(paths.output_dir / "Data_Only_Training_History.csv", index=False)
    pinn.history.to_csv(paths.output_dir / "PINN_Training_History.csv", index=False)
    data_only.predictions.to_csv(paths.output_dir / "Data_Only_Predictions.csv", index=False)
    pinn.predictions.to_csv(paths.output_dir / "Sensor_Constrained_PINN_Predictions.csv", index=False)

    comparison_rows = []
    for name, result in (("DataOnlyEventNetwork", data_only), ("SensorConstrainedEventPINN", pinn)):
        comparison_rows.append({"model": name, "split": "train_event", **result.train_metrics})
        comparison_rows.append({"model": name, "split": "heldout_event", **result.holdout_metrics})
    comparison = pd.DataFrame(comparison_rows)
    comparison.to_csv(paths.output_dir / "Stage4_2_Model_Comparison.csv", index=False)

    sensor_metrics(pinn.predictions).to_csv(paths.output_dir / "PINN_Heldout_Sensor_Metrics.csv", index=False)
    event_metrics(pinn.predictions).to_csv(paths.output_dir / "PINN_Heldout_Event_Metrics.csv", index=False)
    save_prediction_plot(pinn.predictions, paths.output_dir / "PINN_Heldout_Event_Reconstruction.png")
    save_parity_plot(pd.concat([data_only.predictions, pinn.predictions], ignore_index=True), paths.output_dir / "Stage4_2_Heldout_Parity.png")
    save_training_history(pinn.history, paths.output_dir / "PINN_Training_History.png")

    model_payload = {
        "state_dict": pinn.model.state_dict(),
        "model_config": config["model"],
        "scales": pinn.model.scales.__dict__,
        "fitted_parameters": pinn.fitted_parameters,
        "scientific_scope": config["scientific_scope"],
    }
    torch.save(model_payload, paths.output_dir / "W2_180A_Sensor_Constrained_Event_PINN.pt")

    holdout_rows = dataset.loc[dataset["split"].eq("heldout_event")]
    snapshot_condition = holdout_rows.loc[holdout_rows["event_id"].eq(int(config["field_snapshots"]["event_id"]))].iloc[0]
    device = next(pinn.model.parameters()).device
    field = reconstruct_field_snapshot(
        pinn.model,
        snapshot_condition,
        config["field_snapshots"]["relative_times_s"],
        paths.output_dir,
        device,
    )
    field.to_csv(paths.output_dir / "PINN_Reconstructed_Field_Snapshots.csv", index=False)

    data_only_mae = float(data_only.holdout_metrics["mae_C"])
    pinn_mae = float(pinn.holdout_metrics["mae_C"])
    improvement = 100.0 * (data_only_mae - pinn_mae) / data_only_mae if data_only_mae else float("nan")
    summary = {
        "stage": "4.2",
        "status": "completed_first_real_sensor_constrained_PINN_baseline",
        "baseline_build": "W2_180A",
        "training_rows": int(dataset["split"].eq("train_event").sum()),
        "heldout_rows": int(dataset["split"].eq("heldout_event").sum()),
        "heldout_event_ids": [int(x) for x in config["validation"]["heldout_event_ids"]],
        "validation": "whole thermal events withheld from sensor supervision",
        "data_only_holdout_metrics": data_only.holdout_metrics,
        "sensor_constrained_PINN_holdout_metrics": pinn.holdout_metrics,
        "PINN_MAE_improvement_vs_data_only_percent": improvement,
        "fitted_inverse_parameters": pinn.fitted_parameters,
        "physics_residual_diagnostics": pinn.physics_diagnostics,
        "spatial_validation_status": "unvalidated away from the four thermocouple coordinates",
        "full_3D_PINN_status": "not claimed",
        "next_stage": "Stage 4.3 multi-build conditional PINN and leave-one-build-out validation",
    }
    with (paths.output_dir / "Stage4_2_Summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    report_lines = [
        "# Stage 4.2 — first sensor-constrained inverse PINN baseline",
        "",
        "## Scope",
        "",
        "This is a real PINN baseline trained on the audited W2 180 A thermocouple histories.",
        "Automatic differentiation enforces the transient heat equation inside the ST37 substrate cross-section,",
        "with a Gaussian heat-flux boundary, convection, radiation, and APDL-derived thermal-property priors.",
        "It is not presented as a validated full three-dimensional field because only four spatial points are experimentally observed.",
        "",
        "## Validation",
        "",
        f"- Entire held-out events: {summary['heldout_event_ids']}",
        f"- Training rows: {summary['training_rows']}",
        f"- Held-out rows: {summary['heldout_rows']}",
        f"- Data-only held-out MAE: {data_only_mae:.3f} °C",
        f"- PINN held-out MAE: {pinn_mae:.3f} °C",
        f"- PINN MAE change versus data-only network: {improvement:.2f}%",
        "",
        "## Fitted effective parameters",
        "",
        f"- Effective diffusivity: {pinn.fitted_parameters['effective_diffusivity_m2_s']:.6e} m²/s",
        f"- APDL prior diffusivity at 200 °C: {pinn.fitted_parameters['APDL_prior_diffusivity_at_200C_m2_s']:.6e} m²/s",
        f"- Effective convection coefficient: {pinn.fitted_parameters['convection_W_m2K']:.3f} W/m²K",
        f"- Effective arc efficiency: {pinn.fitted_parameters['effective_arc_efficiency']:.3f}",
        "",
        "## Scientific interpretation",
        "",
        "The reconstructed temperature field is physics-constrained but experimentally anchored only at D1, D2, U1, and U2.",
        "Contours between and beyond those sensors are model reconstructions, not direct measurements or numerical-FEM validation.",
        "Stage 4.3 should extend this model across W1/W2/W3 and perform leave-one-build-out validation.",
    ]
    (paths.output_dir / "Stage4_2_Report.md").write_text("\n".join(report_lines), encoding="utf-8")
    return summary
