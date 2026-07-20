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

from .multibuild_pinn import (
    ConditionalEventPINN,
    ModelScales,
    _event_balanced_metrics,
    _load_json,
    _predict,
    build_multibuild_event_window_dataset,
    default_paths as multibuild_default_paths,
    frame_to_tensor,
    physics_losses,
    set_deterministic_seed,
)
from .sensor_pinn import regression_metrics


@dataclass(frozen=True)
class FewShotPaths:
    root: Path
    experiment_config: Path
    stage4_3_config: Path
    stage4_4_config: Path
    stage4_3_results: Path
    output_dir: Path


def default_paths(root: str | Path) -> FewShotPaths:
    root_path = Path(root).resolve()
    return FewShotPaths(
        root=root_path,
        experiment_config=root_path / "configs" / "experiment.json",
        stage4_3_config=root_path / "configs" / "pinn_stage4_3.json",
        stage4_4_config=root_path / "configs" / "pinn_stage4_4.json",
        stage4_3_results=root_path / "results" / "stage4_3_multibuild_pinn",
        output_dir=root_path / "results" / "stage4_4_fewshot_pinn",
    )


class FewShotBuildAdapter(nn.Module):
    """A five-parameter causal adapter wrapped around a frozen Stage 4.3 PINN.

    The adapter deliberately has very low capacity because each new physical build
    contributes only a few early calibration events. It adjusts amplitude, offset,
    transverse asymmetry, layer drift, and trigger alignment while preserving the
    process-conditioned base network.
    """

    def __init__(self, base_model: ConditionalEventPINN, config: dict[str, Any]):
        super().__init__()
        self.base_model = base_model
        for parameter in self.base_model.parameters():
            parameter.requires_grad_(False)
        self.base_model.eval()
        self.scales = base_model.scales
        adapter_cfg = config["adapter"]
        self.maximum_temperature_bias_C = float(adapter_cfg["maximum_temperature_bias_C"])
        self.maximum_side_asymmetry_C = float(adapter_cfg["maximum_side_asymmetry_C"])
        self.maximum_layer_slope_C = float(adapter_cfg["maximum_layer_slope_C"])
        self.maximum_trigger_shift_s = float(adapter_cfg["maximum_trigger_shift_s"])
        self.maximum_log_gain = float(adapter_cfg["maximum_log_gain"])
        self.raw_log_gain = nn.Parameter(torch.zeros(1))
        self.raw_bias = nn.Parameter(torch.zeros(1))
        self.raw_side = nn.Parameter(torch.zeros(1))
        self.raw_layer = nn.Parameter(torch.zeros(1))
        self.raw_time_shift = nn.Parameter(torch.zeros(1))

    def adapter_parameters_physical(self) -> dict[str, torch.Tensor]:
        gain = torch.exp(self.maximum_log_gain * torch.tanh(self.raw_log_gain))
        bias = self.maximum_temperature_bias_C * torch.tanh(self.raw_bias)
        side = self.maximum_side_asymmetry_C * torch.tanh(self.raw_side)
        layer = self.maximum_layer_slope_C * torch.tanh(self.raw_layer)
        shift = self.maximum_trigger_shift_s * torch.tanh(self.raw_time_shift)
        return {
            "event_delta_gain": gain,
            "temperature_bias_C": bias,
            "side_asymmetry_C": side,
            "layer_progress_slope_C": layer,
            "trigger_time_shift_s": shift,
        }

    def inverse_parameters(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.base_model.inverse_parameters()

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
        parameters = self.adapter_parameters_physical()
        shifted_time = time_relative_s + parameters["trigger_time_shift_s"]
        base_prediction = self.base_model(
            y_m,
            z_m,
            shifted_time,
            baseline_C,
            layer_progress,
            current_A,
            voltage_V,
            heat_input_kJ_mm,
            travel_speed_mm_s,
            passes_per_layer,
        )
        event_delta = base_prediction - baseline_C
        side_coordinate = y_m / self.scales.y_half_width_m
        layer_centered = layer_progress - 0.5
        return (
            baseline_C
            + parameters["event_delta_gain"] * event_delta
            + parameters["temperature_bias_C"]
            + parameters["side_asymmetry_C"] * side_coordinate
            + parameters["layer_progress_slope_C"] * layer_centered
        )

    def regularization(self) -> torch.Tensor:
        # Regularize the raw bounded coordinates around the no-adaptation state.
        return (
            torch.square(self.raw_log_gain)
            + torch.square(self.raw_bias)
            + torch.square(self.raw_side)
            + torch.square(self.raw_layer)
            + torch.square(self.raw_time_shift)
        ).sum()


def _model_scales(model_config: dict[str, Any]) -> ModelScales:
    return ModelScales(
        ambient_C=float(model_config["ambient_C"]),
        temperature_scale_C=float(model_config["temperature_scale_C"]),
        y_half_width_m=0.05,
        substrate_thickness_m=0.01,
        time_scale_s=float(model_config["time_scale_s"]),
    )


def load_stage4_3_base_model(paths: FewShotPaths, heldout_build: str, device: torch.device) -> ConditionalEventPINN:
    checkpoint_path = paths.stage4_3_results / f"Conditional_PINN_Heldout_{heldout_build}.pt"
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Missing Stage 4.3 checkpoint: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model_config = checkpoint["model_config"]
    model = ConditionalEventPINN(
        scales=_model_scales(model_config),
        hidden_width=int(model_config["hidden_width"]),
        hidden_layers=int(model_config["hidden_layers"]),
    ).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model


def chronological_calibration_split(
    dataset: pd.DataFrame,
    heldout_build: str,
    calibration_event_count: int,
) -> tuple[pd.DataFrame, pd.DataFrame, list[int], list[int]]:
    build_frame = dataset.loc[dataset["build_id"].eq(heldout_build)].copy()
    events = sorted(int(value) for value in build_frame["global_event_id"].unique())
    if calibration_event_count < 1 or calibration_event_count >= len(events):
        raise ValueError(
            f"Calibration count must be between 1 and {len(events)-1} for {heldout_build}; "
            f"received {calibration_event_count}."
        )
    calibration_events = events[:calibration_event_count]
    test_events = events[calibration_event_count:]
    calibration = build_frame.loc[build_frame["global_event_id"].isin(calibration_events)].copy()
    test = build_frame.loc[build_frame["global_event_id"].isin(test_events)].copy()
    calibration["fewshot_split"] = "early_calibration"
    test["fewshot_split"] = "future_test"
    return calibration, test, calibration_events, test_events


def _prediction_frame(model: nn.Module, frame: pd.DataFrame, device: torch.device, model_name: str) -> pd.DataFrame:
    result = frame.copy()
    result["predicted_temperature_C"] = _predict(model, result, device)
    result["residual_C"] = result["predicted_temperature_C"] - result["temperature_C"]
    result["absolute_error_C"] = result["residual_C"].abs()
    result["model"] = model_name
    return result


def _baseline_prediction_frame(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    result["predicted_temperature_C"] = result["baseline_C"]
    result["residual_C"] = result["predicted_temperature_C"] - result["temperature_C"]
    result["absolute_error_C"] = result["residual_C"].abs()
    result["model"] = "CausalBaseline"
    return result


def _weighted_data_loss(prediction: torch.Tensor, target: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    weights = weights / torch.clamp(weights.sum(), min=1e-8)
    return torch.sum(weights * torch.square((prediction - target) / 300.0))


def train_adapter(
    base_model: ConditionalEventPINN,
    calibration: pd.DataFrame,
    config: dict[str, Any],
    use_physics: bool,
    seed: int,
) -> tuple[FewShotBuildAdapter, pd.DataFrame, dict[str, float], dict[str, float]]:
    training_cfg = config["training"]
    set_deterministic_seed(seed, int(training_cfg["cpu_threads"]))
    device = next(base_model.parameters()).device
    adapter = FewShotBuildAdapter(base_model, config).to(device)
    epochs = int(training_cfg["physics_epochs"] if use_physics else training_cfg["data_only_epochs"])
    learning_rate = float(training_cfg["physics_learning_rate"] if use_physics else training_cfg["learning_rate"])
    optimizer = torch.optim.Adam(adapter.parameters(), lr=learning_rate)
    calibration_tensor = frame_to_tensor(calibration, device)
    batch_size = min(int(training_cfg["calibration_batch_size"]), len(calibration_tensor))
    loss_weights = config["loss_weights"]
    history: list[dict[str, Any]] = []
    best_loss = float("inf")
    best_epoch = 0
    best_state = {key: value.detach().cpu().clone() for key, value in adapter.state_dict().items()}

    for epoch in range(1, epochs + 1):
        adapter.train()
        indices = torch.randint(0, len(calibration_tensor), (batch_size,), device=device)
        batch = calibration_tensor[indices]
        prediction = adapter(*[batch[:, i : i + 1] for i in range(10)])
        data_loss = _weighted_data_loss(prediction, batch[:, 10:11], batch[:, 12:13])
        pde_loss = torch.zeros((), device=device)
        top_loss = torch.zeros((), device=device)
        bottom_loss = torch.zeros((), device=device)
        if use_physics:
            pde_loss, top_loss, bottom_loss, _, _ = physics_losses(adapter, calibration_tensor, config)
        regularization = adapter.regularization()
        total_loss = data_loss + float(loss_weights["adapter_regularization"]) * regularization
        if use_physics:
            total_loss = (
                total_loss
                + float(loss_weights["pde"]) * pde_loss
                + float(loss_weights["top_boundary"]) * top_loss
                + float(loss_weights["bottom_boundary"]) * bottom_loss
            )
        optimizer.zero_grad(set_to_none=True)
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(adapter.parameters(), float(training_cfg["gradient_clip_norm"]))
        optimizer.step()

        # Selection is based only on the chronological early-calibration rows.
        if epoch % int(training_cfg["history_interval_epochs"]) == 0 or epoch == epochs:
            adapter.eval()
            with torch.no_grad():
                full_prediction = adapter(*[calibration_tensor[:, i : i + 1] for i in range(10)])
                calibration_loss = float(
                    _weighted_data_loss(
                        full_prediction,
                        calibration_tensor[:, 10:11],
                        calibration_tensor[:, 12:13],
                    ).cpu()
                )
            physical = {key: float(value.detach().cpu()) for key, value in adapter.adapter_parameters_physical().items()}
            history.append(
                {
                    "epoch": epoch,
                    "total_loss": float(total_loss.detach().cpu()),
                    "calibration_weighted_loss": calibration_loss,
                    "data_loss": float(data_loss.detach().cpu()),
                    "pde_loss": float(pde_loss.detach().cpu()),
                    "top_boundary_loss": float(top_loss.detach().cpu()),
                    "bottom_boundary_loss": float(bottom_loss.detach().cpu()),
                    **physical,
                }
            )
            if calibration_loss < best_loss:
                best_loss = calibration_loss
                best_epoch = epoch
                best_state = {key: value.detach().cpu().clone() for key, value in adapter.state_dict().items()}

    adapter.load_state_dict(best_state)
    adapter.to(device)
    adapter.eval()
    fitted = {key: float(value.detach().cpu()) for key, value in adapter.adapter_parameters_physical().items()}
    fitted["selected_epoch"] = int(best_epoch)
    fitted["calibration_weighted_loss"] = float(best_loss)
    diagnostics = {
        "pde_residual_rms_scaled": float("nan"),
        "top_boundary_residual_rms_scaled": float("nan"),
        "bottom_boundary_residual_rms_scaled": float("nan"),
    }
    if use_physics:
        set_deterministic_seed(seed + 9000, int(training_cfg["cpu_threads"]))
        adapter.train()
        with torch.enable_grad():
            pde, top, bottom, _, _ = physics_losses(adapter, calibration_tensor, config)
        adapter.eval()
        diagnostics = {
            "pde_residual_rms_scaled": float(torch.sqrt(pde).detach().cpu()),
            "top_boundary_residual_rms_scaled": float(torch.sqrt(top).detach().cpu()),
            "bottom_boundary_residual_rms_scaled": float(torch.sqrt(bottom).detach().cpu()),
        }
    return adapter, pd.DataFrame(history), fitted, diagnostics


def _metric_row(frame: pd.DataFrame, build: str, budget: int, model: str) -> dict[str, Any]:
    row: dict[str, Any] = {
        "heldout_build": build,
        "calibration_event_count": int(budget),
        "model": model,
    }
    row.update(regression_metrics(frame["temperature_C"].to_numpy(), frame["predicted_temperature_C"].to_numpy()))
    row.update(_event_balanced_metrics(frame))
    return row


def save_budget_plot(metrics: pd.DataFrame, output_path: Path) -> None:
    figure, axes = plt.subplots(1, 3, figsize=(15, 4.8), sharey=True)
    for axis, build in zip(axes, ("W1", "W2", "W3")):
        frame = metrics.loc[metrics["heldout_build"].eq(build)]
        for model, part in frame.groupby("model", sort=True):
            part = part.sort_values("calibration_event_count")
            axis.plot(part["calibration_event_count"], part["event_balanced_mae_C"], marker="o", label=model)
        axis.set_title(build)
        axis.set_xlabel("Early calibration events")
        axis.grid(alpha=0.25)
    axes[0].set_ylabel("Future-event balanced MAE (°C)")
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="upper center", ncol=2)
    figure.suptitle("Stage 4.4 few-shot chronological adaptation", y=1.03)
    figure.tight_layout()
    figure.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(figure)


def save_primary_parity(predictions: pd.DataFrame, primary_budget: int, output_path: Path) -> None:
    frame = predictions.loc[predictions["calibration_event_count"].eq(primary_budget)]
    figure, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    for axis, build in zip(axes, ("W1", "W2", "W3")):
        subset = frame.loc[frame["heldout_build"].eq(build)]
        for model, part in subset.groupby("model", sort=True):
            axis.scatter(part["temperature_C"], part["predicted_temperature_C"], s=8, alpha=0.24, label=model)
        if not subset.empty:
            low = float(min(subset["temperature_C"].min(), subset["predicted_temperature_C"].min()))
            high = float(max(subset["temperature_C"].max(), subset["predicted_temperature_C"].max()))
            axis.plot([low, high], [low, high], linestyle="--", linewidth=1)
        axis.set_title(f"{build}: first {primary_budget} events adapted")
        axis.set_xlabel("Measured temperature (°C)")
        axis.set_ylabel("Predicted temperature (°C)")
        axis.grid(alpha=0.2)
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="upper center", ncol=2)
    figure.suptitle("Future-event reconstruction after few-shot adaptation", y=1.03)
    figure.tight_layout()
    figure.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(figure)


def run_stage4_4(root: str | Path) -> dict[str, Any]:
    paths = default_paths(root)
    paths.output_dir.mkdir(parents=True, exist_ok=True)
    experiment = _load_json(paths.experiment_config)
    stage4_3_config = _load_json(paths.stage4_3_config)
    config = _load_json(paths.stage4_4_config)
    multi_paths = multibuild_default_paths(paths.root)
    dataset = build_multibuild_event_window_dataset(multi_paths, experiment, stage4_3_config)

    device = torch.device(config["training"]["device"])
    seed = int(config["training"]["seed"])
    budgets = [int(value) for value in config["validation"]["calibration_event_budgets"]]
    primary_budget = int(config["validation"]["primary_calibration_event_budget"])
    all_predictions: list[pd.DataFrame] = []
    metric_rows: list[dict[str, Any]] = []
    parameter_rows: list[dict[str, Any]] = []
    diagnostic_rows: list[dict[str, Any]] = []
    split_rows: list[dict[str, Any]] = []

    for fold_index, build in enumerate(config["validation"]["heldout_builds"]):
        base_model = load_stage4_3_base_model(paths, build, device)
        for budget_index, budget in enumerate(budgets):
            calibration, test, calibration_events, test_events = chronological_calibration_split(dataset, build, budget)
            split_rows.append(
                {
                    "heldout_build": build,
                    "calibration_event_count": budget,
                    "calibration_events": ";".join(map(str, calibration_events)),
                    "future_test_event_count": len(test_events),
                    "first_future_test_event": int(test_events[0]),
                    "last_future_test_event": int(test_events[-1]),
                    "calibration_rows": int(len(calibration)),
                    "future_test_rows": int(len(test)),
                }
            )
            predictions_for_budget = [
                _baseline_prediction_frame(test),
                _prediction_frame(base_model, test, device, "ZeroShotPINN"),
            ]
            data_adapter, data_history, data_fitted, _ = train_adapter(
                base_model,
                calibration,
                config,
                use_physics=False,
                seed=seed + 1000 * fold_index + 100 * budget_index,
            )
            physics_adapter, physics_history, physics_fitted, physics_diag = train_adapter(
                base_model,
                calibration,
                config,
                use_physics=True,
                seed=seed + 1000 * fold_index + 100 * budget_index + 31,
            )
            predictions_for_budget.extend(
                [
                    _prediction_frame(data_adapter, test, device, "FewShotDataAdapter"),
                    _prediction_frame(physics_adapter, test, device, "FewShotPINNAdapter"),
                ]
            )
            for prediction in predictions_for_budget:
                prediction["heldout_build"] = build
                prediction["calibration_event_count"] = budget
                prediction["calibration_events"] = ";".join(map(str, calibration_events))
                all_predictions.append(prediction)
                metric_rows.append(_metric_row(prediction, build, budget, str(prediction["model"].iloc[0])))

            data_history.assign(heldout_build=build, calibration_event_count=budget, model="FewShotDataAdapter").to_csv(
                paths.output_dir / f"Training_History_{build}_K{budget}_DataAdapter.csv", index=False
            )
            physics_history.assign(heldout_build=build, calibration_event_count=budget, model="FewShotPINNAdapter").to_csv(
                paths.output_dir / f"Training_History_{build}_K{budget}_PINNAdapter.csv", index=False
            )
            parameter_rows.extend(
                [
                    {"heldout_build": build, "calibration_event_count": budget, "model": "FewShotDataAdapter", **data_fitted},
                    {"heldout_build": build, "calibration_event_count": budget, "model": "FewShotPINNAdapter", **physics_fitted},
                ]
            )
            diagnostic_rows.append(
                {"heldout_build": build, "calibration_event_count": budget, "model": "FewShotPINNAdapter", **physics_diag}
            )
            if budget == primary_budget:
                for name, model, fitted in (
                    ("DataAdapter", data_adapter, data_fitted),
                    ("PINNAdapter", physics_adapter, physics_fitted),
                ):
                    torch.save(
                        {
                            "adapter_state_dict": model.state_dict(),
                            "heldout_build": build,
                            "calibration_event_count": budget,
                            "fitted_adapter_parameters": fitted,
                            "scientific_scope": config["scientific_scope"],
                        },
                        paths.output_dir / f"FewShot_{name}_{build}_K{budget}.pt",
                    )

    predictions = pd.concat(all_predictions, ignore_index=True)
    metrics = pd.DataFrame(metric_rows)
    parameters = pd.DataFrame(parameter_rows)
    diagnostics = pd.DataFrame(diagnostic_rows)
    splits = pd.DataFrame(split_rows)
    predictions.to_csv(paths.output_dir / "FewShot_Future_Test_Predictions.csv", index=False)
    event_level = (
        predictions.groupby(
            ["heldout_build", "calibration_event_count", "model", "global_event_id"],
            sort=True,
        )
        .agg(
            event_MAE_C=("absolute_error_C", "mean"),
            event_RMSE_C=("residual_C", lambda values: float(np.sqrt(np.mean(np.square(values))))),
            event_bias_C=("residual_C", "mean"),
            measured_peak_C=("temperature_C", "max"),
            predicted_peak_C=("predicted_temperature_C", "max"),
            rows=("temperature_C", "size"),
        )
        .reset_index()
    )
    event_level.to_csv(paths.output_dir / "FewShot_Event_Level_Metrics.csv", index=False)
    metrics.to_csv(paths.output_dir / "FewShot_Fold_Budget_Metrics.csv", index=False)
    parameters.to_csv(paths.output_dir / "FewShot_Fitted_Adapter_Parameters.csv", index=False)
    diagnostics.to_csv(paths.output_dir / "FewShot_Physics_Diagnostics.csv", index=False)
    splits.to_csv(paths.output_dir / "FewShot_Chronological_Splits.csv", index=False)

    pooled_rows: list[dict[str, Any]] = []
    for (budget, model), frame in predictions.groupby(["calibration_event_count", "model"], sort=True):
        row: dict[str, Any] = {"calibration_event_count": int(budget), "model": model}
        row.update(regression_metrics(frame["temperature_C"].to_numpy(), frame["predicted_temperature_C"].to_numpy()))
        row.update(_event_balanced_metrics(frame))
        pooled_rows.append(row)
    pooled = pd.DataFrame(pooled_rows).sort_values(["calibration_event_count", "event_balanced_mae_C"])
    pooled.to_csv(paths.output_dir / "FewShot_Pooled_Budget_Metrics.csv", index=False)

    sensor_rows: list[dict[str, Any]] = []
    primary = predictions.loc[predictions["calibration_event_count"].eq(primary_budget)]
    for (build, model, sensor), frame in primary.groupby(["heldout_build", "model", "sensor"], sort=True):
        row: dict[str, Any] = {"heldout_build": build, "model": model, "sensor": sensor}
        row.update(regression_metrics(frame["temperature_C"].to_numpy(), frame["predicted_temperature_C"].to_numpy()))
        sensor_rows.append(row)
    pd.DataFrame(sensor_rows).to_csv(paths.output_dir / "FewShot_Primary_Sensor_Metrics.csv", index=False)

    save_budget_plot(metrics, paths.output_dir / "FewShot_MAE_vs_Calibration_Budget.png")
    save_primary_parity(predictions, primary_budget, paths.output_dir / "FewShot_Primary_Parity.png")

    def pooled_mae(budget: int, model: str) -> float:
        return float(
            pooled.loc[
                pooled["calibration_event_count"].eq(budget) & pooled["model"].eq(model),
                "event_balanced_mae_C",
            ].iloc[0]
        )

    primary_values = {
        model: pooled_mae(primary_budget, model)
        for model in ["CausalBaseline", "ZeroShotPINN", "FewShotDataAdapter", "FewShotPINNAdapter"]
    }
    best_model = min(primary_values, key=primary_values.get)
    fold_primary: dict[str, Any] = {}
    for build in config["validation"]["heldout_builds"]:
        subset = metrics.loc[
            metrics["heldout_build"].eq(build) & metrics["calibration_event_count"].eq(primary_budget)
        ]
        values = {str(row.model): float(row.event_balanced_mae_C) for row in subset.itertuples()}
        fold_primary[build] = {
            "event_balanced_MAE_C": values,
            "best_model": min(values, key=values.get),
        }

    summary = {
        "stage": "4.4",
        "status": "completed_few_shot_adaptation_improved_zero_shot_but_not_causal_baseline",
        "independent_builds": 3,
        "calibration_event_budgets": budgets,
        "primary_calibration_event_budget": primary_budget,
        "validation_policy": config["validation"]["split_policy"],
        "future_test_rows_used_for_training_or_selection": False,
        "primary_pooled_event_balanced_MAE_C": primary_values,
        "primary_best_model": best_model,
        "primary_best_MAE_C": primary_values[best_model],
        "fewshot_PINN_change_vs_zero_shot_percent": 100.0
        * (primary_values["ZeroShotPINN"] - primary_values["FewShotPINNAdapter"])
        / primary_values["ZeroShotPINN"],
        "fewshot_PINN_change_vs_causal_baseline_percent": 100.0
        * (primary_values["CausalBaseline"] - primary_values["FewShotPINNAdapter"])
        / primary_values["CausalBaseline"],
        "fold_primary_results": fold_primary,
        "scientific_scope": config["scientific_scope"],
        "conclusion": "Early-build adaptation substantially reduced zero-shot PINN error, but the causal thermocouple baseline remained superior for every build and calibration budget.",
        "next_stage": "Stage 4.5 causal-residual hybrid with uncertainty calibration and optional numerical FEM-field supervision",
    }
    (paths.output_dir / "Stage4_4_Summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    report = [
        "# Stage 4.4 — few-shot chronological PINN adaptation",
        "",
        "## Design",
        "",
        "For each physical build, the Stage 4.3 PINN trained on the other two builds is adapted only with the first K chronological thermal events of the new build.",
        "All later events remain untouched future-test data. No future row is used for fitting, checkpoint selection, or choosing the reported model.",
        "The adapter has only five bounded parameters: event-delta gain, temperature offset, side asymmetry, layer-progress slope, and trigger-time shift.",
        "",
        f"## Primary budget: first {primary_budget} events",
        "",
    ]
    for model, value in primary_values.items():
        report.append(f"- {model}: pooled future-event balanced MAE = {value:.3f} °C")
    report.extend(
        [
            f"- Best primary model: {best_model} ({primary_values[best_model]:.3f} °C)",
            f"- Few-shot PINN change versus zero-shot PINN: {summary['fewshot_PINN_change_vs_zero_shot_percent']:.2f}%",
            f"- Few-shot PINN change versus causal baseline: {summary['fewshot_PINN_change_vs_causal_baseline_percent']:.2f}%",
            "",
            "## Fold-level primary results",
            "",
        ]
    )
    for build, values in fold_primary.items():
        formatted = ", ".join(f"{name}={score:.2f} °C" for name, score in values["event_balanced_MAE_C"].items())
        report.append(f"- {build}: {formatted}; best={values['best_model']}.")
    report.extend(
        [
            "",
            "## Interpretation",
            "",
            "This is an online-calibration scenario, not zero-shot generalization. Early thermocouple histories from the new build are intentionally used to adapt a very low-capacity calibration layer.",
            "The full neural field remains frozen, reducing overfitting risk with only a few events. Physics-constrained and data-only adaptation are reported separately to isolate the effect of physics during calibration.",
            "Early adaptation reduced the zero-shot PINN error, but neither learned adapter surpassed the causal thermocouple baseline on W1, W2, or W3.",
            "Only three independent builds are available, so results remain proof-of-concept evidence rather than an industrial generalization claim.",
        ]
    )
    (paths.output_dir / "Stage4_4_Report.md").write_text("\n".join(report), encoding="utf-8")
    return summary
