from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from waam_thermal.config import load_config
from waam_thermal.physics_guided import (
    CAUSAL_PHYSICS_RESIDUAL_FEATURES,
    SCHEDULE_AWARE_PHYSICS_RESIDUAL_FEATURES,
    evaluate_physics_guided_leave_one_build_out,
)

TARGET_COLUMN = "target_next_consensus_peak_C"


def plot_predictions(predictions: pd.DataFrame, output_path: Path) -> None:
    models = list(predictions["model"].drop_duplicates())
    fig, ax = plt.subplots(figsize=(10, 8))
    minimum = float(min(predictions["target_C"].min(), predictions["prediction_C"].min()))
    maximum = float(max(predictions["target_C"].max(), predictions["prediction_C"].max()))
    pad = max(10.0, 0.05 * (maximum - minimum))
    for model in models:
        group = predictions.loc[predictions["model"] == model]
        ax.scatter(group["target_C"], group["prediction_C"], label=model, alpha=0.68)
    ax.plot([minimum - pad, maximum + pad], [minimum - pad, maximum + pad], "--", linewidth=1.2)
    ax.set_xlim(minimum - pad, maximum + pad)
    ax.set_ylim(minimum - pad, maximum + pad)
    ax.set_xlabel("Measured next-event consensus peak (°C)")
    ax.set_ylabel("Predicted next-event consensus peak (°C)")
    ax.set_title("Stage 3 physics-guided leave-one-build-out predictions")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output_path, dpi=220)
    plt.close(fig)


def plot_fold_mae(fold_metrics: pd.DataFrame, output_path: Path) -> None:
    pivot = fold_metrics.pivot(index="held_out_build", columns="model", values="mae_C")
    ax = pivot.plot(kind="bar", figsize=(12, 6))
    ax.set_xlabel("Held-out build")
    ax.set_ylabel("MAE (°C)")
    ax.set_title("Stage 3 leave-one-build-out MAE")
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(title="Model", ncol=2, fontsize=8)
    plt.tight_layout()
    plt.savefig(output_path, dpi=220)
    plt.close()


def plot_sequences(predictions: pd.DataFrame, output_path: Path) -> None:
    selected_models = [
        "Persistence",
        "PhysicsMemoryCausal",
        "PhysicsResidualRidgeCausal",
        "PhysicsResidualRidgeScheduleAware",
        "PhysicsResidualMLPScheduleAware",
    ]
    selected = predictions.loc[predictions["model"].isin(selected_models)].copy()
    sequences = list(selected["sequence_id"].drop_duplicates())
    fig, axes = plt.subplots(len(sequences), 1, figsize=(13, 3.4 * len(sequences)), squeeze=False)
    for ax, sequence in zip(axes[:, 0], sequences):
        group = selected.loc[selected["sequence_id"] == sequence]
        truth = group.drop_duplicates(["event_id"])[["event_id", "target_C"]].sort_values("event_id")
        ax.plot(truth["event_id"], truth["target_C"], marker="o", label="Measured")
        for model_name in selected_models:
            model_group = group.loc[group["model"] == model_name].sort_values("event_id")
            ax.plot(model_group["event_id"], model_group["prediction_C"], marker="o", label=model_name)
        build = str(group["held_out_build"].iloc[0])
        ax.set_title(f"Held-out {build} — sequence {sequence}")
        ax.set_xlabel("Current event ID (target is next event)")
        ax.set_ylabel("Next-event peak (°C)")
        ax.grid(True, alpha=0.25)
        ax.legend(ncol=3, fontsize=8)
    fig.tight_layout()
    fig.savefig(output_path, dpi=220)
    plt.close(fig)


def plot_physics_parameters(parameters: pd.DataFrame, output_path: Path) -> None:
    schedule = parameters.loc[parameters["model"] == "PhysicsMemoryScheduleAware"].copy()
    causal = parameters.loc[parameters["model"] == "PhysicsMemoryCausal"].copy()
    x = np.arange(len(schedule))
    width = 0.36
    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.bar(x - width / 2, causal["tau_s"], width, label="Causal interval proxy")
    ax.bar(x + width / 2, schedule["tau_s"], width, label="Schedule-aware interval")
    ax.set_xticks(x)
    ax.set_xticklabels(schedule["held_out_build"])
    ax.set_xlabel("Held-out build")
    ax.set_ylabel("Fitted thermal memory time constant τ (s)")
    ax.set_title("Training-only lumped thermal-memory parameters")
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=220)
    plt.close(fig)


def write_report(
    dataset: pd.DataFrame,
    pooled: pd.DataFrame,
    folds: pd.DataFrame,
    parameters: pd.DataFrame,
    output_path: Path,
) -> None:
    best = pooled.iloc[0]
    causal = pooled.loc[pooled["model"].str.contains("Causal")].sort_values("mae_C")
    best_causal = causal.iloc[0] if not causal.empty else None
    lines = [
        "# Final Stage 3: Physics-Guided Thermal-Memory Forecasting",
        "",
        "This stage adds a robust lumped thermal-memory model before the machine-learning",
        "residual correction. It is intentionally **not called a full PINN**: the current",
        "thermocouple records do not provide a spatial temperature field or fully documented",
        "heat-source geometry sufficient for a defensible PDE-constrained PINN.",
        "",
        "## Physics model",
        "",
        "The training-only model is:",
        "",
        "`T_next = T_inf + (T_current - T_inf) exp(-Δt/τ) + Q_eff + g ΔT_previous`",
        "",
        "where τ is an effective thermal-memory time constant, Q_eff is an empirical",
        "reheating increment, and g represents short-term peak trend. Parameters are fitted",
        "inside each leave-one-build-out training fold using robust nonlinear least squares.",
        "",
        "## Two operating assumptions",
        "",
        "- **Causal interval proxy:** uses the previous deposition interval as the estimate of",
        "  the next interval. It does not use the future event timestamp.",
        "- **Schedule-aware:** uses the measured next-event interval retrospectively. This is",
        "  deployable only when the next deposition/dwell schedule is known in advance.",
        "  It must not be presented as fully causal otherwise.",
        "",
        "## Dataset and validation",
        "",
        f"- Event-to-event records: **{len(dataset)}**",
        f"- Independent builds: **{dataset['build_id'].nunique()}**",
        f"- Recording sequences: **{dataset['sequence_id'].nunique()}**",
        "- Validation: leave-one-build-out",
        "- No target crosses a logger-reconnection boundary in W1 or W3.",
        "",
        "## Pooled held-out performance",
        "",
        "| Model | n | MAE (°C) | RMSE (°C) | Bias (°C) | R² |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in pooled.itertuples(index=False):
        lines.append(
            f"| {row.model} | {int(row.n)} | {row.mae_C:.2f} | {row.rmse_C:.2f} | {row.bias_C:.2f} | {row.r2:.3f} |"
        )
    lines.extend(
        [
            "",
            f"The lowest pooled MAE is **{best.model}** at **{best.mae_C:.2f} °C**.",
        ]
    )
    if best_causal is not None:
        lines.append(
            f"The best model without the future event interval is **{best_causal.model}** at **{best_causal.mae_C:.2f} °C**."
        )
    lines.extend(
        [
            "",
            "## Held-out build performance",
            "",
            "| Held-out build | Model | MAE (°C) | RMSE (°C) | R² |",
            "|---|---|---:|---:|---:|",
        ]
    )
    for row in folds.sort_values(["held_out_build", "mae_C"]).itertuples(index=False):
        lines.append(
            f"| {row.held_out_build} | {row.model} | {row.mae_C:.2f} | {row.rmse_C:.2f} | {row.r2:.3f} |"
        )
    w3_primary = folds.loc[(folds["held_out_build"] == "W3") & (folds["model"] == "PhysicsResidualRidgeCausal")]
    w3_persistence = folds.loc[(folds["held_out_build"] == "W3") & (folds["model"] == "Persistence")]
    if not w3_primary.empty and not w3_persistence.empty:
        p = w3_primary.iloc[0]
        b = w3_persistence.iloc[0]
        w3_gain = 100.0 * (b["mae_C"] - p["mae_C"]) / b["mae_C"]
        lines.extend([
            "",
            "## W3 reporting caveat",
            "",
            f"The primary causal model reduces W3 MAE by {w3_gain:.1f}% relative to persistence, but its held-out W3 R² is {p['r2']:.3f}.",
            "This negative R² means event-to-event variation is not reproduced reliably. W3 should therefore be described as improved in absolute error, not as successful thermal-trend reconstruction.",
            "W3 also changes valid sensor composition across logger segments after reconnection: S0 uses D1/D2/U1, while S1 uses D2/U1/U2. No target crosses the segment boundary, so this is measurement heterogeneity rather than leakage.",
        ])
    lines.extend(
        [
            "",
            "## Fitted physics parameters",
            "",
            "| Held-out build | Model | τ (s) | Q_eff (°C) | trend gain |",
            "|---|---|---:|---:|---:|",
        ]
    )
    for row in parameters.itertuples(index=False):
        lines.append(
            f"| {row.held_out_build} | {row.model} | {row.tau_s:.1f} | {row.effective_reheat_C:.2f} | {row.trend_gain:.3f} |"
        )
    lines.extend(
        [
            "",
            "## Scientific limits",
            "",
            "- Only three independent builds are available; sequential event records are not independent experiments.",
            "- W1 events are thermal layer cycles containing two opposite-direction overlapping passes.",
            "- Q_eff is a fitted temperature increment, not arc efficiency or volumetric heat flux.",
            "- The schedule-aware ranking benefits from knowing the next event interval. Report it separately from causal models.",
            "- A full spatial PINN remains a later stage requiring sensor coordinates, deposition timing, and spatial/FEM temperature samples.",
            "",
        ]
    )
    output_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=ROOT / "configs" / "experiment.json")
    parser.add_argument("--stage2-dir", default=ROOT / "results" / "stage2_final")
    parser.add_argument("--output-dir", default=ROOT / "results" / "stage3_final")
    args = parser.parse_args()

    config = load_config(args.config)
    stage2_dir = Path(args.stage2_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    dataset_path = stage2_dir / "Causal_Next_Event_Dataset.csv"
    if not dataset_path.exists():
        raise FileNotFoundError(
            "Stage 2.1 dataset was not found. Run python scripts/run_stage2_1.py first."
        )
    dataset = pd.read_csv(dataset_path)
    settings = config.get("stage3", {})
    result = evaluate_physics_guided_leave_one_build_out(
        dataset=dataset,
        target_column=TARGET_COLUMN,
        ambient_temperature_C=float(config["experiment"]["ambient_temperature_C"]),
        causal_residual_features=CAUSAL_PHYSICS_RESIDUAL_FEATURES,
        schedule_residual_features=SCHEDULE_AWARE_PHYSICS_RESIDUAL_FEATURES,
        ridge_alphas=list(settings.get("ridge_alphas", [1, 3, 10, 30, 100, 300, 1000])),
        mlp_seeds=int(settings.get("mlp_seeds", 10)),
        mlp_hidden_units=int(settings.get("mlp_hidden_units", 8)),
        mlp_alpha=float(settings.get("mlp_alpha", 10.0)),
        mlp_max_iter=int(settings.get("mlp_max_iter", 2500)),
    )

    dataset.to_csv(output_dir / "Stage3_Input_Dataset.csv", index=False)
    result.predictions.to_csv(output_dir / "LOBO_Physics_Guided_Predictions.csv", index=False)
    result.fold_metrics.to_csv(output_dir / "LOBO_Physics_Guided_Fold_Metrics.csv", index=False)
    result.pooled_metrics.to_csv(output_dir / "LOBO_Physics_Guided_Pooled_Metrics.csv", index=False)
    result.fitted_parameters.to_csv(output_dir / "Fitted_Thermal_Memory_Parameters.csv", index=False)
    result.ridge_tuning.to_csv(output_dir / "Physics_Residual_Ridge_Tuning.csv", index=False)
    result.mlp_seed_predictions.to_csv(output_dir / "Physics_Residual_MLP_Seeds.csv", index=False)

    manifest = {
        "target": TARGET_COLUMN,
        "validation": "leave-one-build-out",
        "ambient_temperature_C": float(config["experiment"]["ambient_temperature_C"]),
        "causal_models": [
            "Persistence",
            "PhysicsMemoryCausal",
            "PhysicsResidualRidgeCausal",
        ],
        "schedule_aware_models": [
            "PhysicsMemoryScheduleAware",
            "PhysicsResidualRidgeScheduleAware",
            "PhysicsResidualMLPScheduleAware",
        ],
        "causal_residual_features": CAUSAL_PHYSICS_RESIDUAL_FEATURES,
        "schedule_aware_residual_features": SCHEDULE_AWARE_PHYSICS_RESIDUAL_FEATURES,
        "schedule_aware_assumption": "forecast_horizon_s is allowed only if the next deposition interval is known from the planned process schedule.",
        "not_a_full_pinn": True,
    }
    (output_dir / "Stage3_Feature_and_Assumption_Manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )

    plot_predictions(result.predictions, output_dir / "Physics_Guided_Predictions_vs_Truth.png")
    plot_fold_mae(result.fold_metrics, output_dir / "Physics_Guided_MAE_by_Build.png")
    plot_sequences(result.predictions, output_dir / "Physics_Guided_Sequence_Predictions.png")
    plot_physics_parameters(result.fitted_parameters, output_dir / "Thermal_Memory_Time_Constants.png")
    write_report(
        dataset,
        result.pooled_metrics,
        result.fold_metrics,
        result.fitted_parameters,
        output_dir / "Stage3_Report.md",
    )

    causal_metrics = result.pooled_metrics.loc[
        result.pooled_metrics["model"].isin(
            ["Persistence", "PhysicsMemoryCausal", "PhysicsResidualRidgeCausal"]
        )
    ].sort_values("mae_C")
    summary = {
        "forecasting_records": int(len(dataset)),
        "independent_builds": int(dataset["build_id"].nunique()),
        "best_overall_model_by_mae": str(result.pooled_metrics.iloc[0]["model"]),
        "best_overall_mae_C": float(result.pooled_metrics.iloc[0]["mae_C"]),
        "best_causal_model_by_mae": str(causal_metrics.iloc[0]["model"]),
        "best_causal_mae_C": float(causal_metrics.iloc[0]["mae_C"]),
        "validation": "leave-one-build-out",
        "schedule_aware_results_must_be_reported_separately": True,
        "full_pinn_status": "not yet justified by available spatial data",
    }
    (output_dir / "Stage3_Summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    print(json.dumps(summary, indent=2))
    print("\nPooled held-out metrics:")
    print(result.pooled_metrics.to_string(index=False))
    print(f"\nSaved final Stage 3 outputs to: {output_dir}")


if __name__ == "__main__":
    main()
