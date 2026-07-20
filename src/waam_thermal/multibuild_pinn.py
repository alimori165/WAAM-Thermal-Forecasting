from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn

from .materials import thermal_conductivity, thermal_diffusivity
from .sensor_pinn import regression_metrics


@dataclass(frozen=True)
class MultiBuildPaths:
    root: Path
    experiment_config: Path
    stage4_3_config: Path
    events_csv: Path
    stage1_dir: Path
    output_dir: Path


@dataclass(frozen=True)
class ModelScales:
    ambient_C: float
    temperature_scale_C: float
    y_half_width_m: float
    substrate_thickness_m: float
    time_scale_s: float


@dataclass
class FoldResult:
    heldout_build: str
    data_only_model: "ConditionalEventPINN"
    pinn_model: "ConditionalEventPINN"
    data_only_history: pd.DataFrame
    pinn_history: pd.DataFrame
    data_only_predictions: pd.DataFrame
    pinn_predictions: pd.DataFrame
    fitted_parameters: dict[str, float]
    physics_diagnostics: dict[str, float]


def default_paths(root: str | Path) -> MultiBuildPaths:
    root_path = Path(root).resolve()
    return MultiBuildPaths(
        root=root_path,
        experiment_config=root_path / "configs" / "experiment.json",
        stage4_3_config=root_path / "configs" / "pinn_stage4_3.json",
        events_csv=root_path / "results" / "stage1_final" / "Accepted_Thermal_Layer_Events.csv",
        stage1_dir=root_path / "results" / "stage1_final",
        output_dir=root_path / "results" / "stage4_3_multibuild_pinn",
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


def _nearest_indices(sorted_time: np.ndarray, requested: np.ndarray) -> np.ndarray:
    right = np.searchsorted(sorted_time, requested, side="left")
    right = np.clip(right, 0, len(sorted_time) - 1)
    left = np.clip(right - 1, 0, len(sorted_time) - 1)
    choose_left = np.abs(sorted_time[left] - requested) <= np.abs(sorted_time[right] - requested)
    return np.where(choose_left, left, right)


def build_multibuild_event_window_dataset(
    paths: MultiBuildPaths,
    experiment: dict[str, Any],
    config: dict[str, Any],
) -> pd.DataFrame:
    events_all = pd.read_csv(paths.events_csv)
    sensor_mapping = experiment["experiment"]["sensor_mapping"]
    dataset_cfg = config["dataset"]
    rows: list[dict[str, Any]] = []

    for sample_key, sample_spec in experiment["samples"].items():
        if not bool(sample_spec.get("include_in_main_training", False)):
            continue
        events = events_all.loc[events_all["sample"].eq(sample_key)].sort_values("global_event_id")
        if events.empty:
            continue
        cleaned_path = paths.stage1_dir / f"{sample_key}_cleaned_channels.csv"
        if not cleaned_path.exists():
            raise FileNotFoundError(f"Missing cleaned sensor file: {cleaned_path}")
        cleaned = pd.read_csv(cleaned_path)
        time_axis = pd.to_numeric(cleaned["time_s"], errors="coerce").to_numpy(dtype=float)
        if len(time_axis) < 2 or not np.all(np.diff(time_axis) > 0):
            raise ValueError(f"Time axis must be strictly increasing for {sample_key}.")

        weights = sample_spec["channel_weight_overrides"]
        expected_layers = max(1, int(sample_spec["expected_layer_count_approx"]))
        coarse_step = float(dataset_cfg["coarse_step_s"])
        dense_step = float(dataset_cfg["dense_step_s"])
        dense_pre = float(dataset_cfg["dense_pre_trigger_s"])
        dense_post = float(dataset_cfg["dense_post_trigger_s"])
        baseline_window = float(dataset_cfg["baseline_window_s"])
        max_window = float(dataset_cfg["max_event_window_s"])
        min_weight = float(dataset_cfg.get("minimum_sensor_weight", 0.0))

        for _, event in events.iterrows():
            event_start = float(event["start_time_s"])
            trigger = float(event["trigger_time_s"])
            event_end = min(float(event["end_time_s"]), event_start + max_window)
            peak = min(float(event["peak_time_s"]), event_end)
            if event_end <= event_start:
                continue
            coarse_times = np.arange(event_start, event_end + 0.5 * coarse_step, coarse_step)
            dense_start = max(event_start, trigger - dense_pre)
            dense_end = min(event_end, trigger + dense_post)
            dense_times = np.arange(dense_start, dense_end + 0.5 * dense_step, dense_step)
            requested = np.unique(np.concatenate([coarse_times, dense_times, [event_start, trigger, peak, event_end]]))
            indices = np.unique(_nearest_indices(time_axis, requested))
            pre_mask = (time_axis >= max(event_start, trigger - baseline_window)) & (time_axis < trigger)

            for channel, mapping in sensor_mapping.items():
                sensor_weight = float(weights.get(channel, 0.0))
                if sensor_weight < min_weight or channel not in cleaned.columns:
                    continue
                values = pd.to_numeric(cleaned[channel], errors="coerce").to_numpy(dtype=float)
                finite_pre = values[pre_mask & np.isfinite(values)]
                if finite_pre.size:
                    baseline_C = float(np.median(finite_pre))
                else:
                    fallback = values[indices]
                    fallback = fallback[np.isfinite(fallback)]
                    if not fallback.size:
                        continue
                    baseline_C = float(fallback[0])

                for index in indices:
                    temperature = values[index]
                    if not np.isfinite(temperature):
                        continue
                    absolute_time = float(time_axis[index])
                    global_event_id = int(event["global_event_id"])
                    rows.append(
                        {
                            "build_id": str(event["build_id"]),
                            "physical_sample": str(event["physical_sample"]),
                            "sample": sample_key,
                            "sequence_id": str(event["sequence_id"]),
                            "event_id": int(event["event_id"]),
                            "global_event_id": global_event_id,
                            "sensor": channel,
                            "sensor_side": str(mapping["side"]),
                            "sensor_role": str(mapping["role"]),
                            "x_m": float(mapping["x_mm"]) / 1000.0,
                            "y_m": float(mapping["lateral_offset_mm"]) / 1000.0,
                            "z_m": float(mapping["z_mm"]) / 1000.0,
                            "absolute_time_s": absolute_time,
                            "time_relative_trigger_s": absolute_time - trigger,
                            "event_duration_s": float(event_end - event_start),
                            "baseline_C": baseline_C,
                            "temperature_C": float(temperature),
                            "layer_progress": float(min(global_event_id / expected_layers, 1.0)),
                            "current_A": float(sample_spec["current_A"]),
                            "voltage_V": float(sample_spec["voltage_V"]),
                            "travel_speed_mm_s": float(sample_spec["travel_speed_mm_s"]),
                            "heat_input_kJ_mm": float(sample_spec["heat_input_kJ_mm"]),
                            "passes_per_layer": float(sample_spec["passes_per_layer"]),
                            "sensor_model_weight": sensor_weight,
                        }
                    )

    frame = pd.DataFrame(rows)
    if frame.empty:
        raise ValueError("Multi-build event-window dataset is empty.")

    # Each event-sensor history contributes equal total supervised weight. This avoids
    # long cooling windows dominating shorter events and keeps reconnection-downweighted
    # channels from having the same influence as fully trusted channels.
    group_cols = ["build_id", "sample", "global_event_id", "sensor"]
    counts = frame.groupby(group_cols)["temperature_C"].transform("size").astype(float)
    frame["supervision_weight"] = frame["sensor_model_weight"] / counts
    frame["supervision_weight"] *= len(frame) / frame["supervision_weight"].sum()
    return frame.sort_values(["build_id", "global_event_id", "sensor", "absolute_time_s"]).reset_index(drop=True)


class ConditionalEventPINN(nn.Module):
    """Process-conditioned transverse-depth inverse PINN shared across WAAM builds."""

    def __init__(self, scales: ModelScales, hidden_width: int = 72, hidden_layers: int = 4):
        super().__init__()
        input_width = 11
        modules: list[nn.Module] = []
        width = input_width
        for _ in range(hidden_layers):
            linear = nn.Linear(width, hidden_width)
            nn.init.xavier_normal_(linear.weight)
            nn.init.zeros_(linear.bias)
            modules.extend([linear, nn.Tanh()])
            width = hidden_width
        output = nn.Linear(width, 1)
        # Zero-initialized residual head: before learning, the network predicts the
        # causal pre-trigger baseline rather than an arbitrary absolute temperature.
        nn.init.zeros_(output.weight)
        nn.init.zeros_(output.bias)
        modules.append(output)
        self.network = nn.Sequential(*modules)
        self.scales = scales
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
        current_A: torch.Tensor,
        voltage_V: torch.Tensor,
        heat_input_kJ_mm: torch.Tensor,
        travel_speed_mm_s: torch.Tensor,
        passes_per_layer: torch.Tensor,
    ) -> torch.Tensor:
        y_scaled = y_m / self.scales.y_half_width_m
        z_scaled = 2.0 * (z_m + self.scales.substrate_thickness_m) / self.scales.substrate_thickness_m - 1.0
        time_scaled = time_relative_s / self.scales.time_scale_s
        baseline_scaled = (baseline_C - self.scales.ambient_C) / 300.0
        current_scaled = (current_A - 180.0) / 40.0
        voltage_scaled = (voltage_V - 24.0) / 2.0
        heat_scaled = (heat_input_kJ_mm - 1.2) / 0.6
        speed_scaled = (travel_speed_mm_s - 2.1) / 1.3
        passes_scaled = passes_per_layer - 1.0

        pass_duration = 150.0 / torch.clamp(travel_speed_mm_s, min=0.1)
        pulse_1 = torch.exp(-0.5 * torch.square(time_relative_s / 18.0))
        pulse_2 = passes_scaled * torch.exp(-0.5 * torch.square((time_relative_s - pass_duration) / 18.0))
        memory_1 = torch.where(
            time_relative_s >= 0.0,
            torch.exp(-time_relative_s / 300.0),
            torch.zeros_like(time_relative_s),
        )
        memory_2 = passes_scaled * torch.where(
            time_relative_s >= pass_duration,
            torch.exp(-(time_relative_s - pass_duration) / 300.0),
            torch.zeros_like(time_relative_s),
        )
        schedule = pulse_1 + pulse_2 + 0.3 * (memory_1 + memory_2)
        inputs = torch.cat(
            [
                y_scaled,
                z_scaled,
                time_scaled,
                baseline_scaled,
                layer_progress,
                current_scaled,
                voltage_scaled,
                heat_scaled,
                speed_scaled,
                passes_scaled,
                schedule,
            ],
            dim=1,
        )
        normalized_delta = self.network(inputs)
        # Hard causal skip connection: the pre-trigger sensor state is the local
        # initial condition. The network learns only the event-induced temperature
        # change, which is substantially more transferable across builds than an
        # unconstrained absolute-temperature output.
        return baseline_C + self.scales.temperature_scale_C * normalized_delta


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
        "current_A",
        "voltage_V",
        "heat_input_kJ_mm",
        "travel_speed_mm_s",
        "passes_per_layer",
        "temperature_C",
        "event_duration_s",
        "supervision_weight",
    ]
    return torch.as_tensor(frame[columns].to_numpy(dtype=np.float32), dtype=torch.float32, device=device)


def _sample_conditions(train_tensor: torch.Tensor, count: int) -> torch.Tensor:
    indices = torch.randint(0, len(train_tensor), (count,), device=train_tensor.device)
    return train_tensor[indices]


def _sample_time(condition: torch.Tensor, cap_s: float) -> torch.Tensor:
    lower = torch.full((len(condition), 1), -20.0, device=condition.device)
    upper = torch.minimum(condition[:, 11:12], torch.full_like(lower, float(cap_s)))
    return (lower + torch.rand_like(lower) * torch.clamp(upper - lower, min=1.0)).requires_grad_(True)


def physics_losses(
    model: ConditionalEventPINN,
    train_tensor: torch.Tensor,
    config: dict[str, Any],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
    p = config["physics"]
    interior_n = int(p["interior_batch_size"])
    top_n = int(p["top_boundary_batch_size"])
    bottom_n = int(p["bottom_boundary_batch_size"])

    condition = _sample_conditions(train_tensor, interior_n)
    y = (torch.rand(interior_n, 1, device=train_tensor.device) * 0.10 - 0.05).requires_grad_(True)
    z = (torch.rand(interior_n, 1, device=train_tensor.device) * 0.01 - 0.01).requires_grad_(True)
    t = _sample_time(condition, float(p["interior_time_cap_s"]))
    args = [condition[:, i : i + 1] for i in range(3, 10)]
    temperature = model(y, z, t, *args)
    dT_dt = _autograd(temperature, t)
    dT_dy = _autograd(temperature, y)
    d2T_dy2 = _autograd(dT_dy, y)
    dT_dz = _autograd(temperature, z)
    d2T_dz2 = _autograd(dT_dz, z)
    alpha, convection, efficiency = model.inverse_parameters()
    pde_residual = (dT_dt - alpha * (d2T_dy2 + d2T_dz2)) / float(p["pde_residual_scale_K_s"])
    pde_loss = torch.mean(torch.square(pde_residual))

    condition_top = _sample_conditions(train_tensor, top_n)
    y_top = (torch.rand(top_n, 1, device=train_tensor.device) * 0.10 - 0.05).requires_grad_(True)
    z_top = torch.zeros(top_n, 1, device=train_tensor.device, requires_grad=True)
    t_top = _sample_time(condition_top, float(p["top_time_cap_s"]))
    args_top = [condition_top[:, i : i + 1] for i in range(3, 10)]
    top_temperature = model(y_top, z_top, t_top, *args_top)
    top_gradient = _autograd(top_temperature, z_top)
    heat = condition_top[:, 7:8]
    speed = condition_top[:, 8:9]
    passes = condition_top[:, 9:10]
    pass_duration = 150.0 / torch.clamp(speed, min=0.1)
    pulse = torch.exp(-0.5 * torch.square(t_top / 18.0)) + (passes - 1.0) * torch.exp(
        -0.5 * torch.square((t_top - pass_duration) / 18.0)
    )
    power_W = heat * 1000.0 * speed
    sigma = float(p["source_sigma_y_mm"]) / 1000.0
    heat_flux = efficiency * power_W / (2.0 * math.pi * sigma**2) * torch.exp(
        -0.5 * torch.square(y_top / sigma)
    ) * pulse
    conductivity = float(thermal_conductivity(200.0))
    emissivity = float(p["emissivity"])
    sigma_sb = 5.670374419e-8
    ambient_K = model.scales.ambient_C + 273.15
    radiation = emissivity * sigma_sb * (torch.pow(top_temperature + 273.15, 4) - ambient_K**4)
    top_residual = (
        -conductivity * top_gradient
        - (convection * (top_temperature - model.scales.ambient_C) + radiation - heat_flux)
    ) / float(p["top_flux_scale_W_m2"])
    top_loss = torch.mean(torch.square(top_residual))

    condition_bottom = _sample_conditions(train_tensor, bottom_n)
    y_bottom = (torch.rand(bottom_n, 1, device=train_tensor.device) * 0.10 - 0.05).requires_grad_(True)
    z_bottom = torch.full((bottom_n, 1), -0.01, device=train_tensor.device, requires_grad=True)
    t_bottom = _sample_time(condition_bottom, float(p["bottom_time_cap_s"]))
    args_bottom = [condition_bottom[:, i : i + 1] for i in range(3, 10)]
    bottom_temperature = model(y_bottom, z_bottom, t_bottom, *args_bottom)
    bottom_gradient = _autograd(bottom_temperature, z_bottom)
    bottom_residual = (
        conductivity * bottom_gradient - convection * (bottom_temperature - model.scales.ambient_C)
    ) / float(p["bottom_flux_scale_W_m2"])
    bottom_loss = torch.mean(torch.square(bottom_residual))

    alpha_prior = float(thermal_diffusivity(200.0))
    prior_loss = (
        torch.square(torch.log(alpha / alpha_prior))
        + torch.square((convection - float(p["convection_prior_W_m2K"])) / 20.0)
        + torch.square((efficiency - float(p["efficiency_prior"])) / 0.30)
    )
    return pde_loss, top_loss, bottom_loss, prior_loss, {
        "alpha": alpha,
        "convection": convection,
        "efficiency": efficiency,
    }


def _predict(model: ConditionalEventPINN, frame: pd.DataFrame, device: torch.device) -> np.ndarray:
    tensor = frame_to_tensor(frame, device)
    model.eval()
    predictions: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(tensor), 4096):
            batch = tensor[start : start + 4096]
            values = model(*[batch[:, i : i + 1] for i in range(10)])
            predictions.append(values.squeeze(1).cpu().numpy())
    return np.concatenate(predictions) if predictions else np.array([], dtype=float)


def _event_balanced_metrics(frame: pd.DataFrame) -> dict[str, float]:
    if frame.empty:
        return {"event_balanced_mae_C": float("nan"), "event_balanced_rmse_C": float("nan"), "n_events": 0}
    grouped = frame.groupby(["build_id", "global_event_id"], sort=True)
    event_mae = grouped["absolute_error_C"].mean()
    event_mse = grouped["residual_C"].apply(lambda x: float(np.mean(np.square(x.to_numpy(dtype=float)))))
    return {
        "event_balanced_mae_C": float(event_mae.mean()),
        "event_balanced_rmse_C": float(np.sqrt(event_mse.mean())),
        "n_events": int(len(event_mae)),
    }


def _assign_nested_splits(dataset: pd.DataFrame, heldout_build: str) -> pd.DataFrame:
    """Create a build-level test split and event-level inner validation split.

    The outer held-out build is untouched. Within each remaining build, every fifth
    global event is reserved for model/epoch selection. This prevents choosing a
    checkpoint or physics strength from the outer test build.
    """
    frame = dataset.copy()
    frame["split"] = "inner_train"
    frame.loc[frame["build_id"].eq(heldout_build), "split"] = "heldout_build"
    train_build_mask = frame["build_id"].ne(heldout_build)
    inner_val_mask = train_build_mask & frame["global_event_id"].mod(5).eq(0)
    frame.loc[inner_val_mask, "split"] = "inner_validation"
    if not frame["split"].eq("inner_validation").any():
        raise ValueError(f"No inner-validation events for fold {heldout_build}.")
    return frame


def _prediction_frame(
    model: ConditionalEventPINN,
    frame: pd.DataFrame,
    device: torch.device,
    model_name: str,
) -> pd.DataFrame:
    result = frame.copy()
    result["predicted_temperature_C"] = _predict(model, result, device)
    result["residual_C"] = result["predicted_temperature_C"] - result["temperature_C"]
    result["absolute_error_C"] = result["residual_C"].abs()
    result["model"] = model_name
    return result


def _baseline_prediction_frame(frame: pd.DataFrame, model_name: str = "CausalBaseline") -> pd.DataFrame:
    result = frame.copy()
    result["predicted_temperature_C"] = result["baseline_C"]
    result["residual_C"] = result["predicted_temperature_C"] - result["temperature_C"]
    result["absolute_error_C"] = result["residual_C"].abs()
    result["model"] = model_name
    return result


def _event_mae_from_predictions(frame: pd.DataFrame) -> float:
    return float(
        frame.groupby(["build_id", "global_event_id"], sort=True)["absolute_error_C"].mean().mean()
    )


def train_fold_model(
    dataset: pd.DataFrame,
    heldout_build: str,
    config: dict[str, Any],
    use_physics: bool,
    seed: int,
    epochs: int,
    initial_state_dict: dict[str, torch.Tensor] | None = None,
    learning_rate: float | None = None,
) -> tuple[ConditionalEventPINN, pd.DataFrame, pd.DataFrame, dict[str, float], dict[str, float], dict[str, Any]]:
    fold = _assign_nested_splits(dataset, heldout_build)
    fit_frame = fold.loc[fold["split"].eq("inner_train")].reset_index(drop=True)
    inner_validation = fold.loc[fold["split"].eq("inner_validation")].reset_index(drop=True)
    heldout = fold.loc[fold["split"].eq("heldout_build")].reset_index(drop=True)
    if fit_frame.empty or inner_validation.empty or heldout.empty:
        raise ValueError(f"Invalid nested LOBO split for {heldout_build}.")

    cfg = config["training"]
    set_deterministic_seed(seed, int(cfg["cpu_threads"]))
    device_name = str(cfg.get("device", "cpu"))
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
    model = ConditionalEventPINN(
        scales,
        hidden_width=int(config["model"]["hidden_width"]),
        hidden_layers=int(config["model"]["hidden_layers"]),
    ).to(device)
    if initial_state_dict is not None:
        model.load_state_dict(initial_state_dict)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(learning_rate or cfg["learning_rate"]))
    fit_tensor = frame_to_tensor(fit_frame, device)
    batch_size = int(cfg["data_batch_size"])
    history: list[dict[str, float]] = []

    best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    initial_validation_prediction = _prediction_frame(
        model, inner_validation, device, "ConditionalPINN" if use_physics else "ConditionalDataOnly"
    )
    best_validation_mae = _event_mae_from_predictions(initial_validation_prediction)
    best_epoch = 0

    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        indices = torch.randint(0, len(fit_tensor), (batch_size,), device=device)
        batch = fit_tensor[indices]
        prediction = model(*[batch[:, i : i + 1] for i in range(10)])
        target = batch[:, 10:11]
        weights = batch[:, 12:13]
        squared = torch.square((prediction - target) / scales.temperature_scale_C)
        data_loss = torch.sum(weights * squared) / torch.clamp(torch.sum(weights), min=1e-12)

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
            pde_loss, top_loss, bottom_loss, prior_loss, parameters = physics_losses(model, fit_tensor, config)
            ramp = min(1.0, epoch / max(1, int(cfg["physics_ramp_epochs"])))
            lw = config["loss_weights"]
            total_loss = data_loss + ramp * (
                float(lw["pde"]) * pde_loss
                + float(lw["top_boundary"]) * top_loss
                + float(lw["bottom_boundary"]) * bottom_loss
                + float(lw["inverse_parameter_prior"]) * prior_loss
            )
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg["gradient_clip_norm"]))
        optimizer.step()

        evaluate_now = epoch % int(cfg["history_interval_epochs"]) == 0 or epoch == epochs
        if evaluate_now:
            validation_prediction = _prediction_frame(
                model,
                inner_validation,
                device,
                "ConditionalPINN" if use_physics else "ConditionalDataOnly",
            )
            validation_mae = _event_mae_from_predictions(validation_prediction)
            history.append(
                {
                    "epoch": epoch,
                    "total_loss": float(total_loss.detach().cpu()),
                    "data_loss": float(data_loss.detach().cpu()),
                    "pde_loss": float(pde_loss.detach().cpu()),
                    "top_boundary_loss": float(top_loss.detach().cpu()),
                    "bottom_boundary_loss": float(bottom_loss.detach().cpu()),
                    "inner_validation_event_balanced_mae_C": validation_mae,
                    "effective_diffusivity_m2_s": float(parameters["alpha"].detach().cpu()),
                    "convection_W_m2K": float(parameters["convection"].detach().cpu()),
                    "effective_arc_efficiency": float(parameters["efficiency"].detach().cpu()),
                }
            )
            if validation_mae < best_validation_mae:
                best_validation_mae = validation_mae
                best_epoch = epoch
                best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.to(device)
    model.eval()
    predictions = pd.concat(
        [
            _prediction_frame(model, fit_frame.assign(split="inner_train"), device, "ConditionalPINN" if use_physics else "ConditionalDataOnly"),
            _prediction_frame(model, inner_validation.assign(split="inner_validation"), device, "ConditionalPINN" if use_physics else "ConditionalDataOnly"),
            _prediction_frame(model, heldout.assign(split="heldout_build"), device, "ConditionalPINN" if use_physics else "ConditionalDataOnly"),
        ],
        ignore_index=True,
    )
    alpha, convection, efficiency = model.inverse_parameters()
    fitted = {
        "effective_diffusivity_m2_s": float(alpha.detach().cpu()),
        "APDL_prior_diffusivity_at_200C_m2_s": float(thermal_diffusivity(200.0)),
        "convection_W_m2K": float(convection.detach().cpu()),
        "effective_arc_efficiency": float(efficiency.detach().cpu()),
    }
    diagnostics = {
        "pde_residual_rms_scaled": float("nan"),
        "top_boundary_residual_rms_scaled": float("nan"),
        "bottom_boundary_residual_rms_scaled": float("nan"),
    }
    if use_physics:
        set_deterministic_seed(seed + 1000, int(cfg["cpu_threads"]))
        model.train()
        with torch.enable_grad():
            pde, top, bottom, _, _ = physics_losses(model, fit_tensor, config)
        model.eval()
        diagnostics = {
            "pde_residual_rms_scaled": float(torch.sqrt(pde).detach().cpu()),
            "top_boundary_residual_rms_scaled": float(torch.sqrt(top).detach().cpu()),
            "bottom_boundary_residual_rms_scaled": float(torch.sqrt(bottom).detach().cpu()),
        }
    selection = {
        "selected_epoch": int(best_epoch),
        "inner_validation_event_balanced_mae_C": float(best_validation_mae),
        "inner_validation_events": int(inner_validation.groupby(["build_id", "global_event_id"]).ngroups),
    }
    return model, pd.DataFrame(history), predictions, fitted, diagnostics, selection

def _fold_metrics(predictions: pd.DataFrame, heldout_build: str) -> dict[str, Any]:
    test = predictions.loc[predictions["split"].eq("heldout_build")]
    row = {"heldout_build": heldout_build, "model": str(test["model"].iloc[0])}
    row.update(regression_metrics(test["temperature_C"].to_numpy(), test["predicted_temperature_C"].to_numpy()))
    row.update(_event_balanced_metrics(test))
    return row


def _process_range_status(dataset: pd.DataFrame, heldout_build: str) -> str:
    train = dataset.loc[dataset["build_id"].ne(heldout_build)]
    test = dataset.loc[dataset["build_id"].eq(heldout_build)]
    current = float(test["current_A"].iloc[0])
    heat = float(test["heat_input_kJ_mm"].iloc[0])
    current_inside = float(train["current_A"].min()) <= current <= float(train["current_A"].max())
    heat_inside = float(train["heat_input_kJ_mm"].min()) <= heat <= float(train["heat_input_kJ_mm"].max())
    passes_seen = float(test["passes_per_layer"].iloc[0]) in set(train["passes_per_layer"].unique())
    if current_inside and heat_inside and passes_seen:
        return "interpolation"
    details = []
    if not current_inside or not heat_inside:
        details.append("process extrapolation")
    if not passes_seen:
        details.append("unseen pass-count regime")
    return "; ".join(details)


def save_parity_plot(predictions: pd.DataFrame, output_path: Path) -> None:
    test = predictions.loc[predictions["split"].eq("heldout_build")]
    figure, axes = plt.subplots(1, 3, figsize=(15, 4.7))
    for axis, build in zip(axes, ("W1", "W2", "W3")):
        frame = test.loc[test["heldout_build"].eq(build)]
        for model, part in frame.groupby("model", sort=True):
            axis.scatter(part["temperature_C"], part["predicted_temperature_C"], s=9, alpha=0.25, label=model)
        if not frame.empty:
            lo = float(min(frame["temperature_C"].min(), frame["predicted_temperature_C"].min()))
            hi = float(max(frame["temperature_C"].max(), frame["predicted_temperature_C"].max()))
            axis.plot([lo, hi], [lo, hi], linestyle="--", linewidth=1)
        axis.set_title(f"Held out {build}")
        axis.set_xlabel("Measured temperature (°C)")
        axis.set_ylabel("Predicted temperature (°C)")
        axis.grid(alpha=0.2)
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="upper center", ncol=2)
    figure.suptitle("Stage 4.3 leave-one-build-out conditional reconstruction", y=1.03)
    figure.tight_layout()
    figure.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(figure)


def save_fold_mae_plot(metrics: pd.DataFrame, output_path: Path) -> None:
    pivot = metrics.pivot(index="heldout_build", columns="model", values="event_balanced_mae_C")
    axis = pivot.plot(kind="bar", figsize=(8, 5), rot=0)
    axis.set_ylabel("Event-balanced MAE (°C)")
    axis.set_title("Stage 4.3 LOBO event-balanced error")
    axis.grid(axis="y", alpha=0.2)
    axis.figure.tight_layout()
    axis.figure.savefig(output_path, dpi=220)
    plt.close(axis.figure)


def run_stage4_3(
    root: str | Path,
    data_epochs_override: int | None = None,
    physics_epochs_override: int | None = None,
) -> dict[str, Any]:
    paths = default_paths(root)
    paths.output_dir.mkdir(parents=True, exist_ok=True)
    experiment = _load_json(paths.experiment_config)
    config = _load_json(paths.stage4_3_config)
    dataset = build_multibuild_event_window_dataset(paths, experiment, config)
    dataset.to_csv(paths.output_dir / "MultiBuild_Event_Window_Dataset.csv", index=False)

    all_predictions: list[pd.DataFrame] = []
    metric_rows: list[dict[str, Any]] = []
    parameter_rows: list[dict[str, Any]] = []
    diagnostic_rows: list[dict[str, Any]] = []
    selection_rows: list[dict[str, Any]] = []
    selected_predictions: list[pd.DataFrame] = []
    seed = int(config["training"]["seed"])
    data_epochs = int(data_epochs_override if data_epochs_override is not None else config["training"]["data_only_epochs"])
    physics_epochs = int(physics_epochs_override if physics_epochs_override is not None else config["training"]["physics_finetune_epochs"])

    for fold_index, heldout_build in enumerate(config["validation"]["heldout_builds"]):
        fold_seed = seed + 101 * fold_index
        fold_dataset = _assign_nested_splits(dataset, heldout_build)
        baseline_predictions = _baseline_prediction_frame(fold_dataset)
        baseline_predictions["heldout_build"] = heldout_build
        baseline_predictions["process_range_status"] = _process_range_status(dataset, heldout_build)

        data_model, data_history, data_predictions, _, _, data_selection = train_fold_model(
            dataset,
            heldout_build,
            config,
            use_physics=False,
            seed=fold_seed,
            epochs=data_epochs,
        )
        pinn_model, pinn_history, pinn_predictions, fitted, diagnostics, pinn_selection = train_fold_model(
            dataset,
            heldout_build,
            config,
            use_physics=True,
            seed=fold_seed,
            epochs=physics_epochs,
            initial_state_dict={k: v.detach().clone() for k, v in data_model.state_dict().items()},
            learning_rate=float(config["training"]["physics_finetune_learning_rate"]),
        )

        for predictions in (baseline_predictions, data_predictions, pinn_predictions):
            predictions["heldout_build"] = heldout_build
            predictions["process_range_status"] = _process_range_status(dataset, heldout_build)
            all_predictions.append(predictions)
            metric_rows.append(_fold_metrics(predictions, heldout_build))

        baseline_inner = baseline_predictions.loc[baseline_predictions["split"].eq("inner_validation")]
        baseline_inner_mae = _event_mae_from_predictions(baseline_inner)
        candidates = {
            "CausalBaseline": baseline_inner_mae,
            "ConditionalDataOnly": float(data_selection["inner_validation_event_balanced_mae_C"]),
            "ConditionalPINN": float(pinn_selection["inner_validation_event_balanced_mae_C"]),
        }
        selected_model = min(candidates, key=candidates.get)
        selected_source = {
            "CausalBaseline": baseline_predictions,
            "ConditionalDataOnly": data_predictions,
            "ConditionalPINN": pinn_predictions,
        }[selected_model]
        selected = selected_source.loc[selected_source["split"].eq("heldout_build")].copy()
        selected["model"] = "NestedSelectedModel"
        selected["selected_component"] = selected_model
        selected_predictions.append(selected)
        metric_rows.append(_fold_metrics(selected, heldout_build))
        selection_rows.append(
            {
                "heldout_build": heldout_build,
                "selected_component": selected_model,
                "baseline_inner_validation_event_balanced_mae_C": baseline_inner_mae,
                "data_only_inner_validation_event_balanced_mae_C": float(data_selection["inner_validation_event_balanced_mae_C"]),
                "PINN_inner_validation_event_balanced_mae_C": float(pinn_selection["inner_validation_event_balanced_mae_C"]),
                "data_only_selected_epoch": int(data_selection["selected_epoch"]),
                "PINN_selected_epoch": int(pinn_selection["selected_epoch"]),
            }
        )

        data_history.assign(heldout_build=heldout_build, model="ConditionalDataOnly").to_csv(
            paths.output_dir / f"Training_History_{heldout_build}_DataOnly.csv", index=False
        )
        pinn_history.assign(heldout_build=heldout_build, model="ConditionalPINN").to_csv(
            paths.output_dir / f"Training_History_{heldout_build}_PINN.csv", index=False
        )
        parameter_rows.append({"heldout_build": heldout_build, **fitted})
        diagnostic_rows.append({"heldout_build": heldout_build, **diagnostics})
        torch.save(
            {
                "state_dict": pinn_model.state_dict(),
                "heldout_build": heldout_build,
                "model_config": config["model"],
                "fitted_parameters": fitted,
                "nested_selection": selection_rows[-1],
                "scientific_scope": config["scientific_scope"],
            },
            paths.output_dir / f"Conditional_PINN_Heldout_{heldout_build}.pt",
        )

    predictions = pd.concat(all_predictions, ignore_index=True)
    selected_all = pd.concat(selected_predictions, ignore_index=True)
    predictions.to_csv(paths.output_dir / "LOBO_Conditional_PINN_All_Predictions.csv", index=False)
    selected_all.to_csv(paths.output_dir / "LOBO_Nested_Selected_Predictions.csv", index=False)
    metrics = pd.DataFrame(metric_rows)
    metrics["process_range_status"] = metrics["heldout_build"].map(
        {build: _process_range_status(dataset, build) for build in config["validation"]["heldout_builds"]}
    )
    metrics.to_csv(paths.output_dir / "LOBO_Conditional_PINN_Fold_Metrics.csv", index=False)
    pd.DataFrame(parameter_rows).to_csv(paths.output_dir / "LOBO_Fitted_Inverse_Parameters.csv", index=False)
    pd.DataFrame(diagnostic_rows).to_csv(paths.output_dir / "LOBO_Physics_Residual_Diagnostics.csv", index=False)
    pd.DataFrame(selection_rows).to_csv(paths.output_dir / "Nested_Model_Selection.csv", index=False)

    heldout = pd.concat(
        [predictions.loc[predictions["split"].eq("heldout_build")], selected_all],
        ignore_index=True,
    )
    pooled_rows = []
    for model_name, frame in heldout.groupby("model", sort=True):
        row = {"model": model_name}
        row.update(regression_metrics(frame["temperature_C"].to_numpy(), frame["predicted_temperature_C"].to_numpy()))
        row.update(_event_balanced_metrics(frame))
        pooled_rows.append(row)
    pooled = pd.DataFrame(pooled_rows).sort_values("event_balanced_mae_C")
    pooled.to_csv(paths.output_dir / "LOBO_Conditional_PINN_Pooled_Metrics.csv", index=False)

    sensor_rows = []
    for (heldout_build, model_name, sensor), frame in heldout.groupby(["heldout_build", "model", "sensor"], sort=True):
        row = {"heldout_build": heldout_build, "model": model_name, "sensor": sensor}
        row.update(regression_metrics(frame["temperature_C"].to_numpy(), frame["predicted_temperature_C"].to_numpy()))
        sensor_rows.append(row)
    pd.DataFrame(sensor_rows).to_csv(paths.output_dir / "LOBO_Sensor_Metrics.csv", index=False)

    # Plot only matched benchmark models; nested-selected predictions are summarized separately.
    save_parity_plot(predictions, paths.output_dir / "LOBO_Conditional_PINN_Parity.png")
    save_fold_mae_plot(metrics.loc[metrics["model"].isin(["CausalBaseline", "ConditionalDataOnly", "ConditionalPINN", "NestedSelectedModel"])], paths.output_dir / "LOBO_Event_Balanced_MAE.png")

    def pooled_value(model: str, column: str) -> float:
        return float(pooled.loc[pooled["model"].eq(model), column].iloc[0])

    baseline_mae = pooled_value("CausalBaseline", "event_balanced_mae_C")
    data_mae = pooled_value("ConditionalDataOnly", "event_balanced_mae_C")
    pinn_mae = pooled_value("ConditionalPINN", "event_balanced_mae_C")
    selected_mae = pooled_value("NestedSelectedModel", "event_balanced_mae_C")
    pinn_vs_data = 100.0 * (data_mae - pinn_mae) / data_mae
    pinn_vs_baseline = 100.0 * (baseline_mae - pinn_mae) / baseline_mae
    selected_vs_baseline = 100.0 * (baseline_mae - selected_mae) / baseline_mae

    fold_changes = {}
    for build in config["validation"]["heldout_builds"]:
        dm = metrics.loc[(metrics["heldout_build"].eq(build)) & metrics["model"].eq("ConditionalDataOnly"), "event_balanced_mae_C"].iloc[0]
        pm = metrics.loc[(metrics["heldout_build"].eq(build)) & metrics["model"].eq("ConditionalPINN"), "event_balanced_mae_C"].iloc[0]
        bm = metrics.loc[(metrics["heldout_build"].eq(build)) & metrics["model"].eq("CausalBaseline"), "event_balanced_mae_C"].iloc[0]
        sm = metrics.loc[(metrics["heldout_build"].eq(build)) & metrics["model"].eq("NestedSelectedModel"), "event_balanced_mae_C"].iloc[0]
        fold_changes[build] = {
            "PINN_vs_data_only_percent": 100.0 * (float(dm) - float(pm)) / float(dm),
            "PINN_vs_causal_baseline_percent": 100.0 * (float(bm) - float(pm)) / float(bm),
            "nested_selected_vs_causal_baseline_percent": 100.0 * (float(bm) - float(sm)) / float(bm),
        }

    summary = {
        "stage": "4.3",
        "status": "completed_strict_LOBO_but_cross_build_transfer_failed",
        "independent_builds": 3,
        "dataset_rows": int(len(dataset)),
        "events_by_build": {k: int(v) for k, v in dataset.groupby("build_id")["global_event_id"].nunique().items()},
        "validation": config["validation"],
        "pooled_event_balanced_MAE_C": {
            "causal_baseline": baseline_mae,
            "conditional_data_only": data_mae,
            "conditional_PINN": pinn_mae,
            "nested_selected_model": selected_mae,
        },
        "PINN_change_percent": {
            "vs_data_only": pinn_vs_data,
            "vs_causal_baseline": pinn_vs_baseline,
        },
        "nested_selected_change_vs_causal_baseline_percent": selected_vs_baseline,
        "fold_changes_percent": fold_changes,
        "nested_selection": selection_rows,
        "process_range_status": {
            build: _process_range_status(dataset, build) for build in config["validation"]["heldout_builds"]
        },
        "scientific_scope": config["scientific_scope"],
        "cross_build_conclusion": "The causal pre-trigger baseline outperformed both learned conditional models on every outer held-out build. Physics fine-tuning improved the matched data-only model slightly, but did not overcome build-level distribution shift.",
        "next_stage": "Stage 4.4 few-shot build adaptation using early layers, followed by optional FEM numerical-field supervision",
    }
    with (paths.output_dir / "Stage4_3_Summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    report = [
        "# Stage 4.3 — nested conditional multi-build sensor-constrained PINN",
        "",
        "## Validation design",
        "",
        "The outer loop withholds one complete physical build. Within the two remaining builds, every fifth audited thermal event is reserved for inner checkpoint and model selection.",
        "No outer held-out-build temperature row is used for fitting, early stopping, or choosing between the causal baseline, data-only network, and PINN.",
        "The held-out event still supplies its causal pre-trigger thermocouple baseline; this is not a sensor-free zero-shot model.",
        "",
        "## Pooled outer-test results",
        "",
        f"- Causal baseline event-balanced MAE: {baseline_mae:.3f} °C",
        f"- Conditional data-only event-balanced MAE: {data_mae:.3f} °C",
        f"- Conditional PINN event-balanced MAE: {pinn_mae:.3f} °C",
        f"- Nested-selected event-balanced MAE: {selected_mae:.3f} °C",
        f"- PINN change versus data-only: {pinn_vs_data:.2f}%",
        f"- PINN change versus causal baseline: {pinn_vs_baseline:.2f}%",
        f"- Nested-selected change versus causal baseline: {selected_vs_baseline:.2f}%",
        "",
        "## Fold interpretation",
        "",
    ]
    selection_by_build = {row["heldout_build"]: row["selected_component"] for row in selection_rows}
    for build in config["validation"]["heldout_builds"]:
        changes = fold_changes[build]
        report.append(
            f"- {build}: selected {selection_by_build[build]}; PINN vs data-only {changes['PINN_vs_data_only_percent']:.2f}%; "
            f"PINN vs causal baseline {changes['PINN_vs_causal_baseline_percent']:.2f}%; {_process_range_status(dataset, build)}."
        )
    report.extend(
        [
            "",
            "## Scientific interpretation",
            "",
            "The PINN is a real physics-constrained model, but strict cross-build transfer failed: the causal pre-trigger baseline outperformed all learned candidates in every outer fold.",
            "Inner event validation strongly favored the learned models, yet that choice did not transfer to a new physical build. This is direct evidence of build-level distribution shift and shows why row-level or within-build validation would be misleading.",
            "The nested selector is retained as a diagnostic only and is not recommended for deployment.",
            "Only three independent builds are available. W2 is process interpolation when withheld; W1 and W3 require extrapolation, and W1 introduces an unseen double-pass regime.",
            "Spatial contours remain physics-consistent reconstructions anchored at four thermocouple locations, not FEM-validated temperature fields.",
        ]
    )
    (paths.output_dir / "Stage4_3_Report.md").write_text("\n".join(report), encoding="utf-8")
    return summary
