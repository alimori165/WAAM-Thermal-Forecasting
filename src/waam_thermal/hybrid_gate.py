from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from .fewshot_pinn import (
    FewShotPaths,
    chronological_calibration_split,
    default_paths as fewshot_default_paths,
    load_stage4_3_base_model,
)
from .multibuild_pinn import (
    _event_balanced_metrics,
    _load_json,
    _predict,
    build_multibuild_event_window_dataset,
    default_paths as multibuild_default_paths,
)
from .sensor_pinn import regression_metrics


@dataclass(frozen=True)
class HybridPaths:
    root: Path
    experiment_config: Path
    stage4_3_config: Path
    stage4_5_config: Path
    output_dir: Path


def default_paths(root: str | Path) -> HybridPaths:
    root_path = Path(root).resolve()
    return HybridPaths(
        root=root_path,
        experiment_config=root_path / "configs" / "experiment.json",
        stage4_3_config=root_path / "configs" / "pinn_stage4_3.json",
        stage4_5_config=root_path / "configs" / "pinn_stage4_5.json",
        output_dir=root_path / "results" / "stage4_5_hybrid_gate",
    )


def _prediction_metrics(frame: pd.DataFrame, prediction: np.ndarray) -> dict[str, float]:
    work = frame.copy()
    work["predicted_temperature_C"] = np.asarray(prediction, dtype=float)
    work["residual_C"] = work["predicted_temperature_C"] - work["temperature_C"]
    work["absolute_error_C"] = work["residual_C"].abs()
    result = regression_metrics(
        work["temperature_C"].to_numpy(),
        work["predicted_temperature_C"].to_numpy(),
    )
    result.update(_event_balanced_metrics(work))
    return result


def _event_balanced_mae(frame: pd.DataFrame, prediction: np.ndarray) -> float:
    return float(_prediction_metrics(frame, prediction)["event_balanced_mae_C"])


def alpha_grid(config: dict[str, Any]) -> np.ndarray:
    blend = config["residual_blend"]
    low = float(blend["alpha_grid_min"])
    high = float(blend["alpha_grid_max"])
    step = float(blend["alpha_grid_step"])
    count = int(round((high - low) / step)) + 1
    return np.linspace(low, high, count)


def select_convex_alpha(
    frame: pd.DataFrame,
    baseline_prediction: np.ndarray,
    pinn_prediction: np.ndarray,
    grid: np.ndarray,
) -> tuple[float, pd.DataFrame]:
    rows: list[dict[str, float]] = []
    for alpha in grid:
        prediction = baseline_prediction + float(alpha) * (pinn_prediction - baseline_prediction)
        rows.append(
            {
                "alpha": float(alpha),
                "event_balanced_mae_C": _event_balanced_mae(frame, prediction),
            }
        )
    tuning = pd.DataFrame(rows).sort_values(["event_balanced_mae_C", "alpha"], kind="mergesort")
    return float(tuning.iloc[0]["alpha"]), tuning.sort_values("alpha").reset_index(drop=True)


def leave_one_event_out_calibration(
    calibration: pd.DataFrame,
    baseline_prediction: np.ndarray,
    pinn_prediction: np.ndarray,
    grid: np.ndarray,
) -> tuple[np.ndarray, list[float], pd.DataFrame]:
    events = sorted(int(value) for value in calibration["global_event_id"].unique())
    oof_prediction = np.full(len(calibration), np.nan, dtype=float)
    selected_alphas: list[float] = []
    rows: list[dict[str, Any]] = []
    event_array = calibration["global_event_id"].to_numpy()
    for event_id in events:
        validation_mask = event_array == event_id
        training_mask = ~validation_mask
        train = calibration.loc[training_mask]
        alpha, _ = select_convex_alpha(
            train,
            baseline_prediction[training_mask],
            pinn_prediction[training_mask],
            grid,
        )
        selected_alphas.append(alpha)
        event_prediction = baseline_prediction[validation_mask] + alpha * (
            pinn_prediction[validation_mask] - baseline_prediction[validation_mask]
        )
        oof_prediction[validation_mask] = event_prediction
        event_frame = calibration.loc[validation_mask]
        baseline_mae = _event_balanced_mae(event_frame, baseline_prediction[validation_mask])
        hybrid_mae = _event_balanced_mae(event_frame, event_prediction)
        rows.append(
            {
                "heldout_calibration_event": int(event_id),
                "selected_alpha": float(alpha),
                "baseline_event_MAE_C": baseline_mae,
                "hybrid_event_MAE_C": hybrid_mae,
                "event_improvement_C": baseline_mae - hybrid_mae,
            }
        )
    if np.isnan(oof_prediction).any():
        raise RuntimeError("Incomplete leave-one-event-out predictions.")
    return oof_prediction, selected_alphas, pd.DataFrame(rows)


def conformal_half_width(
    calibration: pd.DataFrame,
    oof_prediction: np.ndarray,
    coverage: float,
    minimum_half_width_C: float,
) -> float:
    # Event-balanced residual quantile: each event contributes equal total weight.
    work = calibration[["global_event_id", "temperature_C"]].copy()
    work["absolute_residual_C"] = np.abs(oof_prediction - work["temperature_C"].to_numpy())
    event_sizes = work.groupby("global_event_id")["global_event_id"].transform("size").to_numpy()
    weights = 1.0 / np.maximum(event_sizes, 1)
    order = np.argsort(work["absolute_residual_C"].to_numpy())
    values = work["absolute_residual_C"].to_numpy()[order]
    weights = weights[order]
    cumulative = np.cumsum(weights) / np.sum(weights)
    index = int(np.searchsorted(cumulative, coverage, side="left"))
    index = min(index, len(values) - 1)
    return float(max(minimum_half_width_C, values[index]))


def gate_decision(
    calibration: pd.DataFrame,
    baseline_prediction: np.ndarray,
    oof_prediction: np.ndarray,
    selected_alphas: list[float],
    config: dict[str, Any],
) -> dict[str, Any]:
    blend = config["residual_blend"]
    baseline_mae = _event_balanced_mae(calibration, baseline_prediction)
    oof_mae = _event_balanced_mae(calibration, oof_prediction)
    relative_improvement = (baseline_mae - oof_mae) / max(baseline_mae, 1e-12)
    alphas = np.asarray(selected_alphas, dtype=float)
    alpha_iqr = float(np.quantile(alphas, 0.75) - np.quantile(alphas, 0.25))
    reasons: list[str] = []
    if calibration["global_event_id"].nunique() < int(blend["minimum_calibration_events_to_open_gate"]):
        reasons.append("insufficient_calibration_events")
    if relative_improvement < float(blend["minimum_oof_relative_improvement"]):
        reasons.append("insufficient_oof_improvement")
    if float(np.median(alphas)) <= 0.0:
        reasons.append("nonpositive_median_alpha")
    if alpha_iqr > float(blend["maximum_oof_alpha_iqr"]):
        reasons.append("unstable_alpha_across_events")
    return {
        "gate_open": len(reasons) == 0,
        "gate_reasons": ";".join(reasons) if reasons else "calibration_evidence_supports_correction",
        "calibration_baseline_event_balanced_MAE_C": baseline_mae,
        "calibration_oof_hybrid_event_balanced_MAE_C": oof_mae,
        "calibration_oof_relative_improvement": float(relative_improvement),
        "oof_alpha_median": float(np.median(alphas)),
        "oof_alpha_iqr": alpha_iqr,
        "oof_alpha_min": float(np.min(alphas)),
        "oof_alpha_max": float(np.max(alphas)),
    }


def _make_prediction_frame(
    frame: pd.DataFrame,
    prediction: np.ndarray,
    model_name: str,
    lower: np.ndarray | None = None,
    upper: np.ndarray | None = None,
) -> pd.DataFrame:
    result = frame.copy()
    result["predicted_temperature_C"] = np.asarray(prediction, dtype=float)
    result["residual_C"] = result["predicted_temperature_C"] - result["temperature_C"]
    result["absolute_error_C"] = result["residual_C"].abs()
    result["model"] = model_name
    if lower is not None and upper is not None:
        result["prediction_lower_C"] = np.asarray(lower, dtype=float)
        result["prediction_upper_C"] = np.asarray(upper, dtype=float)
        result["interval_covered"] = (
            result["temperature_C"].ge(result["prediction_lower_C"])
            & result["temperature_C"].le(result["prediction_upper_C"])
        )
    return result


def _metric_row(frame: pd.DataFrame, build: str, budget: int, model: str) -> dict[str, Any]:
    row: dict[str, Any] = {
        "heldout_build": build,
        "calibration_event_count": int(budget),
        "model": model,
    }
    row.update(regression_metrics(frame["temperature_C"].to_numpy(), frame["predicted_temperature_C"].to_numpy()))
    row.update(_event_balanced_metrics(frame))
    if "interval_covered" in frame.columns:
        row["pointwise_interval_coverage"] = float(frame["interval_covered"].mean())
        event_coverage = frame.groupby("global_event_id")["interval_covered"].mean()
        row["event_balanced_interval_coverage"] = float(event_coverage.mean())
        row["mean_interval_width_C"] = float(
            (frame["prediction_upper_C"] - frame["prediction_lower_C"]).mean()
        )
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
    figure.suptitle("Stage 4.5 safe residual hybrid", y=1.03)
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
        axis.set_title(build)
        axis.set_xlabel("Measured temperature (°C)")
        axis.set_ylabel("Predicted temperature (°C)")
        axis.grid(alpha=0.2)
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="upper center", ncol=2)
    figure.suptitle(f"Stage 4.5 future predictions after first {primary_budget} events", y=1.03)
    figure.tight_layout()
    figure.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(figure)


def save_gate_plot(gates: pd.DataFrame, output_path: Path) -> None:
    figure, axis = plt.subplots(figsize=(9, 5))
    positions = np.arange(len(gates))
    colors = ["tab:green" if value else "tab:gray" for value in gates["gate_open"]]
    axis.bar(positions, 100.0 * gates["calibration_oof_relative_improvement"], color=colors)
    labels = [f"{row.heldout_build}\nK={row.calibration_event_count}" for row in gates.itertuples()]
    axis.set_xticks(positions, labels)
    axis.axhline(5.0, linestyle="--", linewidth=1, label="5% gate threshold")
    axis.set_ylabel("LOEO calibration improvement vs baseline (%)")
    axis.set_title("Uncertainty gate decisions (green=open, gray=fallback)")
    axis.grid(axis="y", alpha=0.25)
    axis.legend()
    figure.tight_layout()
    figure.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(figure)


def run_stage4_5(root: str | Path) -> dict[str, Any]:
    paths = default_paths(root)
    paths.output_dir.mkdir(parents=True, exist_ok=True)
    experiment = _load_json(paths.experiment_config)
    stage4_3_config = _load_json(paths.stage4_3_config)
    config = _load_json(paths.stage4_5_config)
    fewshot_paths: FewShotPaths = fewshot_default_paths(paths.root)
    dataset = build_multibuild_event_window_dataset(
        multibuild_default_paths(paths.root),
        experiment,
        stage4_3_config,
    )
    device = torch.device(config["runtime"]["device"])
    torch.set_num_threads(int(config["runtime"]["cpu_threads"]))
    grid = alpha_grid(config)
    budgets = [int(value) for value in config["validation"]["calibration_event_budgets"]]
    primary_budget = int(config["validation"]["primary_calibration_event_budget"])

    all_predictions: list[pd.DataFrame] = []
    metric_rows: list[dict[str, Any]] = []
    gate_rows: list[dict[str, Any]] = []
    tuning_rows: list[pd.DataFrame] = []
    oof_rows: list[pd.DataFrame] = []

    for build in config["validation"]["heldout_builds"]:
        model = load_stage4_3_base_model(fewshot_paths, build, device)
        build_frame = dataset.loc[dataset["build_id"].eq(build)].copy()
        build_frame["zero_shot_PINN_C"] = _predict(model, build_frame, device)
        for budget in budgets:
            calibration, test, calibration_events, test_events = chronological_calibration_split(
                build_frame,
                build,
                budget,
            )
            baseline_cal = calibration["baseline_C"].to_numpy(dtype=float)
            pinn_cal = calibration["zero_shot_PINN_C"].to_numpy(dtype=float)
            baseline_test = test["baseline_C"].to_numpy(dtype=float)
            pinn_test = test["zero_shot_PINN_C"].to_numpy(dtype=float)

            final_alpha, tuning = select_convex_alpha(calibration, baseline_cal, pinn_cal, grid)
            tuning = tuning.assign(heldout_build=build, calibration_event_count=budget)
            tuning_rows.append(tuning)
            oof_prediction, oof_alphas, oof_detail = leave_one_event_out_calibration(
                calibration,
                baseline_cal,
                pinn_cal,
                grid,
            )
            oof_detail = oof_detail.assign(heldout_build=build, calibration_event_count=budget)
            oof_rows.append(oof_detail)
            decision = gate_decision(calibration, baseline_cal, oof_prediction, oof_alphas, config)
            correction_cap = float(
                np.quantile(
                    np.abs(pinn_cal - baseline_cal),
                    float(config["residual_blend"]["disagreement_clip_quantile"]),
                )
            )
            applied_alpha = final_alpha if decision["gate_open"] else 0.0
            clipped_delta_test = np.clip(
                pinn_test - baseline_test,
                -correction_cap,
                correction_cap,
            )
            ungated_prediction = baseline_test + final_alpha * clipped_delta_test
            hybrid_prediction = baseline_test + applied_alpha * clipped_delta_test

            coverage = float(config["uncertainty"]["conformal_coverage"])
            half_width = conformal_half_width(
                calibration,
                oof_prediction,
                coverage,
                float(config["uncertainty"]["minimum_interval_half_width_C"]),
            )
            lower = hybrid_prediction - half_width
            upper = hybrid_prediction + half_width

            prediction_frames = [
                _make_prediction_frame(test, baseline_test, "CausalBaseline"),
                _make_prediction_frame(test, pinn_test, "ZeroShotPINN"),
                _make_prediction_frame(test, ungated_prediction, "UngatedResidualBlend"),
                _make_prediction_frame(test, hybrid_prediction, "UncertaintyGatedHybrid", lower, upper),
            ]
            for prediction_frame in prediction_frames:
                prediction_frame["heldout_build"] = build
                prediction_frame["calibration_event_count"] = budget
                prediction_frame["selected_alpha"] = final_alpha
                prediction_frame["applied_alpha"] = applied_alpha
                prediction_frame["gate_open"] = bool(decision["gate_open"])
                prediction_frame["correction_cap_C"] = correction_cap
                prediction_frame["conformal_half_width_C"] = half_width
                all_predictions.append(prediction_frame)
                metric_rows.append(
                    _metric_row(
                        prediction_frame,
                        build,
                        budget,
                        str(prediction_frame["model"].iloc[0]),
                    )
                )

            gate_rows.append(
                {
                    "heldout_build": build,
                    "calibration_event_count": budget,
                    "calibration_events": ";".join(map(str, calibration_events)),
                    "future_test_event_count": len(test_events),
                    "selected_alpha_all_calibration": final_alpha,
                    "applied_alpha": applied_alpha,
                    "correction_cap_C": correction_cap,
                    "conformal_half_width_C": half_width,
                    **decision,
                }
            )

    predictions = pd.concat(all_predictions, ignore_index=True)
    metrics = pd.DataFrame(metric_rows)
    gates = pd.DataFrame(gate_rows)
    tuning = pd.concat(tuning_rows, ignore_index=True)
    oof_detail = pd.concat(oof_rows, ignore_index=True)

    predictions.to_csv(
        paths.output_dir / "Hybrid_Future_Test_Predictions.csv.gz",
        index=False,
        compression={"method": "gzip", "compresslevel": 6, "mtime": 0},
    )
    metrics.to_csv(paths.output_dir / "Hybrid_Fold_Budget_Metrics.csv", index=False)
    gates.to_csv(paths.output_dir / "Hybrid_Gate_Decisions.csv", index=False)
    tuning.to_csv(paths.output_dir / "Hybrid_Alpha_Tuning.csv", index=False)
    oof_detail.to_csv(paths.output_dir / "Hybrid_Calibration_LOEO_Diagnostics.csv", index=False)

    pooled_rows: list[dict[str, Any]] = []
    for (budget, model_name), frame in predictions.groupby(["calibration_event_count", "model"], sort=True):
        row: dict[str, Any] = {"calibration_event_count": int(budget), "model": model_name}
        row.update(regression_metrics(frame["temperature_C"].to_numpy(), frame["predicted_temperature_C"].to_numpy()))
        row.update(_event_balanced_metrics(frame))
        if "interval_covered" in frame.columns and frame["interval_covered"].notna().any():
            covered = frame["interval_covered"].dropna().astype(bool)
            row["pointwise_interval_coverage"] = float(covered.mean())
            hybrid = frame.loc[frame["interval_covered"].notna()]
            row["event_balanced_interval_coverage"] = float(
                hybrid.groupby("global_event_id")["interval_covered"].mean().mean()
            )
            row["mean_interval_width_C"] = float(
                (hybrid["prediction_upper_C"] - hybrid["prediction_lower_C"]).mean()
            )
        pooled_rows.append(row)
    pooled = pd.DataFrame(pooled_rows).sort_values(["calibration_event_count", "event_balanced_mae_C"])
    pooled.to_csv(paths.output_dir / "Hybrid_Pooled_Budget_Metrics.csv", index=False)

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
    event_level.to_csv(paths.output_dir / "Hybrid_Event_Level_Metrics.csv", index=False)

    save_budget_plot(metrics, paths.output_dir / "Hybrid_MAE_vs_Calibration_Budget.png")
    save_primary_parity(predictions, primary_budget, paths.output_dir / "Hybrid_Primary_Parity.png")
    save_gate_plot(gates, paths.output_dir / "Hybrid_Gate_Decisions.png")

    def pooled_mae(budget: int, model_name: str) -> float:
        return float(
            pooled.loc[
                pooled["calibration_event_count"].eq(budget) & pooled["model"].eq(model_name),
                "event_balanced_mae_C",
            ].iloc[0]
        )

    primary_values = {
        model_name: pooled_mae(primary_budget, model_name)
        for model_name in [
            "CausalBaseline",
            "ZeroShotPINN",
            "UngatedResidualBlend",
            "UncertaintyGatedHybrid",
        ]
    }
    fold_primary: dict[str, Any] = {}
    for build in config["validation"]["heldout_builds"]:
        subset = metrics.loc[
            metrics["heldout_build"].eq(build)
            & metrics["calibration_event_count"].eq(primary_budget)
        ]
        values = {str(row.model): float(row.event_balanced_mae_C) for row in subset.itertuples()}
        decision_row = gates.loc[
            gates["heldout_build"].eq(build)
            & gates["calibration_event_count"].eq(primary_budget)
        ].iloc[0]
        fold_primary[build] = {
            "event_balanced_MAE_C": values,
            "gate_open": bool(decision_row["gate_open"]),
            "applied_alpha": float(decision_row["applied_alpha"]),
            "gate_reason": str(decision_row["gate_reasons"]),
            "best_model": min(values, key=values.get),
        }

    hybrid_mae = primary_values["UncertaintyGatedHybrid"]
    baseline_mae = primary_values["CausalBaseline"]
    summary = {
        "stage": "4.5",
        "status": "completed_safe_hybrid_gate",
        "independent_builds": 3,
        "calibration_event_budgets": budgets,
        "primary_calibration_event_budget": primary_budget,
        "validation_policy": config["validation"]["split_policy"],
        "future_test_rows_used_for_training_or_selection": False,
        "primary_pooled_event_balanced_MAE_C": primary_values,
        "primary_hybrid_change_vs_causal_baseline_percent": 100.0 * (baseline_mae - hybrid_mae) / baseline_mae,
        "primary_hybrid_change_vs_zero_shot_PINN_percent": 100.0
        * (primary_values["ZeroShotPINN"] - hybrid_mae)
        / primary_values["ZeroShotPINN"],
        "primary_gate_open_builds": [
            row.heldout_build
            for row in gates.loc[gates["calibration_event_count"].eq(primary_budget)].itertuples()
            if bool(row.gate_open)
        ],
        "fold_primary_results": fold_primary,
        "scientific_scope": config["scientific_scope"],
        "conclusion": "The gate retained the causal fallback where early-build evidence rejected the PINN correction and applied only a bounded convex residual correction where leave-one-event-out calibration supported it.",
        "next_stage": "Stage 4.6 manuscript-ready uncertainty analysis and optional incorporation of numerical FEM nodal fields if they become available",
    }
    (paths.output_dir / "Stage4_5_Summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    report = [
        "# Stage 4.5 — uncertainty-gated causal/PINN residual hybrid",
        "",
        "## Design",
        "",
        "The causal thermocouple baseline is the mandatory fallback. The zero-shot PINN is allowed to modify it only through a convex residual correction.",
        "The residual blend coefficient is selected using only the first K chronological events of the held-out build.",
        "Gate reliability is assessed with leave-one-calibration-event-out predictions; future test events are never used for tuning, gating, clipping, or interval calibration.",
        "If the gate is closed, the hybrid prediction is exactly the causal baseline.",
        "",
        f"## Primary budget: first {primary_budget} events",
        "",
    ]
    for model_name, value in primary_values.items():
        report.append(f"- {model_name}: pooled future-event balanced MAE = {value:.3f} °C")
    report.extend(
        [
            f"- Hybrid change versus causal baseline: {summary['primary_hybrid_change_vs_causal_baseline_percent']:.2f}%",
            f"- Hybrid change versus zero-shot PINN: {summary['primary_hybrid_change_vs_zero_shot_PINN_percent']:.2f}%",
            f"- Gate-open builds: {', '.join(summary['primary_gate_open_builds']) or 'none'}",
            "",
            "## Fold-level decisions",
            "",
        ]
    )
    for build, values in fold_primary.items():
        formatted = ", ".join(f"{name}={score:.2f} °C" for name, score in values["event_balanced_MAE_C"].items())
        report.append(
            f"- {build}: gate_open={values['gate_open']}, alpha={values['applied_alpha']:.2f}, "
            f"reason={values['gate_reason']}; {formatted}."
        )
    report.extend(
        [
            "",
            "## Interpretation",
            "",
            "This stage does not assume that a PINN is always safer than a simple causal predictor. The correction is explicitly rejected when early-build out-of-fold evidence is insufficient or unstable.",
            "The prediction intervals are calibrated from leave-one-event-out residuals on the early calibration events and should be interpreted as exploratory because only three independent builds are available.",
            "The approach is leakage-free at the build and chronological-event levels, but it is not a substitute for validation on additional physical builds or independent spatial temperature measurements.",
        ]
    )
    (paths.output_dir / "Stage4_5_Report.md").write_text("\n".join(report), encoding="utf-8")
    return summary
