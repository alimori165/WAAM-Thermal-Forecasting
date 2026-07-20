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

from waam_thermal.causal_features import (
    CAUSAL_FEATURES,
    PROCESS_FEATURES,
    TARGET_COLUMN,
    build_causal_next_event_dataset,
    extract_causal_event_features,
)
from waam_thermal.config import load_config
from waam_thermal.forecasting import evaluate_leave_one_build_out


def _load_stage1_tables(stage1_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    events_path = stage1_dir / "Candidate_Deposition_Events.csv"
    qc_path = stage1_dir / "Sensor_QC.csv"
    if not events_path.exists() or not qc_path.exists():
        raise FileNotFoundError(
            "Final Stage 1 outputs were not found. Run python scripts/run_stage1.py first."
        )
    return pd.read_csv(events_path), pd.read_csv(qc_path)


def plot_predictions(predictions: pd.DataFrame, output_path: Path) -> None:
    models = list(predictions["model"].drop_duplicates())
    fig, ax = plt.subplots(figsize=(9, 7))
    minimum = float(min(predictions["target_C"].min(), predictions["prediction_C"].min()))
    maximum = float(max(predictions["target_C"].max(), predictions["prediction_C"].max()))
    pad = max(10.0, 0.05 * (maximum - minimum))
    for model in models:
        group = predictions.loc[predictions["model"] == model]
        ax.scatter(group["target_C"], group["prediction_C"], label=model, alpha=0.72)
    ax.plot([minimum - pad, maximum + pad], [minimum - pad, maximum + pad], "--", linewidth=1.2)
    ax.set_xlim(minimum - pad, maximum + pad)
    ax.set_ylim(minimum - pad, maximum + pad)
    ax.set_xlabel("Measured next-event consensus peak (°C)")
    ax.set_ylabel("Predicted next-event consensus peak (°C)")
    ax.set_title("Leave-one-build-out predictions")
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=220)
    plt.close(fig)


def plot_fold_mae(fold_metrics: pd.DataFrame, output_path: Path) -> None:
    pivot = fold_metrics.pivot(index="held_out_build", columns="model", values="mae_C")
    ax = pivot.plot(kind="bar", figsize=(10, 6))
    ax.set_xlabel("Held-out build")
    ax.set_ylabel("MAE (°C)")
    ax.set_title("Leave-one-build-out MAE by held-out build")
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(title="Model", ncol=2)
    plt.tight_layout()
    plt.savefig(output_path, dpi=220)
    plt.close()


def plot_sequence(predictions: pd.DataFrame, output_path: Path) -> None:
    selected = predictions.loc[
        predictions["model"].isin(["Persistence", "RidgeDeltaCausal", "MLPDeltaEnsemble"])
    ].copy()
    sequence_column = "sequence_id" if "sequence_id" in selected.columns else "sample"
    sequences = list(selected[sequence_column].drop_duplicates())
    fig, axes = plt.subplots(len(sequences), 1, figsize=(12, 3.4 * len(sequences)), squeeze=False)
    for ax, sequence in zip(axes[:, 0], sequences):
        group = selected.loc[selected[sequence_column] == sequence]
        truth = (
            group.drop_duplicates(["event_id"])[["event_id", "target_C"]]
            .sort_values("event_id")
        )
        ax.plot(truth["event_id"], truth["target_C"], marker="o", label="Measured")
        for model in ["Persistence", "RidgeDeltaCausal", "MLPDeltaEnsemble"]:
            model_group = group.loc[group["model"] == model].sort_values("event_id")
            ax.plot(model_group["event_id"], model_group["prediction_C"], marker="o", label=model)
        build = str(group["held_out_build"].iloc[0])
        ax.set_title(f"Held-out {build} — sequence {sequence}")
        ax.set_xlabel("Current event ID within recording segment (target is next event)")
        ax.set_ylabel("Next-event peak (°C)")
        ax.grid(True, alpha=0.25)
        ax.legend(ncol=4)
    fig.tight_layout()
    fig.savefig(output_path, dpi=220)
    plt.close(fig)

def plot_mlp_uncertainty(predictions: pd.DataFrame, output_path: Path) -> None:
    group = predictions.loc[predictions["model"] == "MLPDeltaEnsemble"].copy()
    sort_columns = ["held_out_build"]
    if "sequence_id" in group.columns:
        sort_columns.append("sequence_id")
    sort_columns.append("event_id")
    group = group.sort_values(sort_columns)
    x = np.arange(len(group))
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(x, group["target_C"], marker="o", label="Measured")
    ax.errorbar(
        x,
        group["prediction_C"],
        yerr=group["prediction_std_C"],
        marker="o",
        linestyle="none",
        capsize=3,
        label="MLP delta ensemble ±1 SD",
    )
    if "recording_segment_id" in group.columns:
        labels = [
            f"{b}-{seg}-E{e}"
            for b, seg, e in zip(
                group["held_out_build"], group["recording_segment_id"], group["event_id"]
            )
        ]
    else:
        labels = [f"{b}-E{e}" for b, e in zip(group["held_out_build"], group["event_id"])]
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=90)
    ax.set_ylabel("Next-event consensus peak (°C)")
    ax.set_title("MLP initialization uncertainty under leave-one-build-out testing")
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=220)
    plt.close(fig)


def write_report(
    dataset: pd.DataFrame,
    pooled_metrics: pd.DataFrame,
    fold_metrics: pd.DataFrame,
    output_path: Path,
) -> None:
    best = pooled_metrics.iloc[0]
    lines = [
        "# Final Stage 2: Segmented, Leakage-Aware Next-Layer Forecasting",
        "",
        "Stage 2 forecasts the **next observable deposition event** after the current",
        "thermal peak. Features are truncated at the current event peak; post-peak cooling,",
        "event-end boundaries, and the future forecast horizon are not used as model inputs.",
        "",
        "## Dataset",
        "",
        f"- Forecasting records: **{len(dataset)}**",
        f"- Independent builds: **{dataset['build_id'].nunique()}**",
        f"- Independent recording sequences: **{dataset['sequence_id'].nunique() if 'sequence_id' in dataset.columns else dataset['sample'].nunique()}**",
        "- Validation: leave-one-build-out (W1, W2, and W3 held out in turn)",
        "- W1 and W3 logger-restart segments are separate sequences; no target crosses a reconnection boundary.",
        "- W1 events are interpreted as thermal layer cycles; each cycle contains two opposite-direction deposition passes.",
        "",
        "## Pooled held-out performance",
        "",
        "| Model | n | MAE (°C) | RMSE (°C) | Bias (°C) | R² |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in pooled_metrics.itertuples(index=False):
        lines.append(
            f"| {row.model} | {int(row.n)} | {row.mae_C:.2f} | {row.rmse_C:.2f} | "
            f"{row.bias_C:.2f} | {row.r2:.3f} |"
        )
    lines.extend(
        [
            "",
            f"The lowest pooled held-out MAE was obtained by **{best.model}** "
            f"({best.mae_C:.2f} °C). This ranking is exploratory because only three",
            "independent builds are available.",
            "",
            "## Held-out build metrics",
            "",
            "| Held-out build | Model | MAE (°C) | RMSE (°C) | R² |",
            "|---|---|---:|---:|---:|",
        ]
    )
    for row in fold_metrics.sort_values(["held_out_build", "mae_C"]).itertuples(index=False):
        lines.append(
            f"| {row.held_out_build} | {row.model} | {row.mae_C:.2f} | "
            f"{row.rmse_C:.2f} | {row.r2:.3f} |"
        )
    lines.extend(
        [
            "",
            "## Interpretation limits",
            "",
            f"- The {len(dataset)} event-to-event records are not independent experiments; the true",
            "  independent sample size is three builds.",
            "- Process settings are constant within each build, so held-out-build prediction",
            "  requires extrapolation to an unseen process condition.",
            "- The MLP is reported as a multi-seed ensemble because initialization uncertainty",
            "  is material for this small dataset.",
            "- These results are baselines for Stage 3 physics-guided modelling, not evidence",
            "  of deployment-ready closed-loop control.",
            "",
        ]
    )
    output_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=ROOT / "configs" / "experiment.json")
    parser.add_argument("--stage1-dir", default=ROOT / "results" / "stage1_final")
    parser.add_argument("--output-dir", default=ROOT / "results" / "stage2_final")
    args = parser.parse_args()

    config = load_config(args.config)
    stage1_dir = Path(args.stage1_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    events_all, qc_all = _load_stage1_tables(stage1_dir)
    causal_frames: list[pd.DataFrame] = []
    for sample, process in config["samples"].items():
        clean_path = stage1_dir / f"{sample}_cleaned_channels.csv"
        if not clean_path.exists():
            raise FileNotFoundError(f"Missing final Stage 1 cleaned data: {clean_path}")
        clean = pd.read_csv(clean_path)
        events = events_all.loc[events_all["sample"] == sample].copy()
        qc = qc_all.loc[qc_all["sample"] == sample].copy()
        causal = extract_causal_event_features(
            clean=clean,
            events=events,
            qc=qc,
            sample_name=sample,
            process=process,
            baseline_window_s=20.0,
        )
        causal_frames.append(causal)

    causal_events = pd.concat(causal_frames, ignore_index=True)
    dataset = build_causal_next_event_dataset(causal_events)

    stage2_settings = config.get("stage2", {})
    result = evaluate_leave_one_build_out(
        dataset=dataset,
        process_features=PROCESS_FEATURES,
        causal_features=CAUSAL_FEATURES,
        target_column=TARGET_COLUMN,
        ridge_alphas=list(stage2_settings.get("ridge_alphas", [0.01, 0.1, 1, 10, 100, 1000])),
        mlp_seeds=int(stage2_settings.get("mlp_seeds", 20)),
        mlp_hidden_units=int(stage2_settings.get("mlp_hidden_units", 8)),
        mlp_alpha=float(stage2_settings.get("mlp_alpha", 1.0)),
        mlp_max_iter=int(stage2_settings.get("mlp_max_iter", 5000)),
    )

    causal_events.to_csv(output_dir / "Causal_Event_Features.csv", index=False)
    dataset.to_csv(output_dir / "Causal_Next_Event_Dataset.csv", index=False)
    result.predictions.to_csv(output_dir / "LOBO_Predictions.csv", index=False)
    result.fold_metrics.to_csv(output_dir / "LOBO_Fold_Metrics.csv", index=False)
    result.pooled_metrics.to_csv(output_dir / "LOBO_Pooled_Metrics.csv", index=False)
    result.mlp_seed_predictions.to_csv(output_dir / "MLP_Seed_Predictions.csv", index=False)
    result.ridge_tuning.to_csv(output_dir / "Ridge_Tuning.csv", index=False)

    manifest = {
        "target": TARGET_COLUMN,
        "process_features": PROCESS_FEATURES,
        "causal_features": CAUSAL_FEATURES,
        "explicitly_excluded_future_information": [
            "event end time and post-peak cooling features",
            "valley-defined event duration",
            "actual forecast_horizon_s",
            "all target_next_* columns",
        ],
    }
    (output_dir / "Feature_Manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )

    plot_predictions(result.predictions, output_dir / "Predictions_vs_Truth.png")
    plot_fold_mae(result.fold_metrics, output_dir / "MAE_by_Heldout_Build.png")
    plot_sequence(result.predictions, output_dir / "Sequence_Predictions.png")
    plot_mlp_uncertainty(result.predictions, output_dir / "MLP_Uncertainty.png")
    write_report(
        dataset,
        result.pooled_metrics,
        result.fold_metrics,
        output_dir / "Stage2_Report.md",
    )

    summary = {
        "forecasting_records": int(len(dataset)),
        "independent_builds": int(dataset["build_id"].nunique()),
        "records_by_build": dataset["build_id"].value_counts().sort_index().to_dict(),
        "records_by_sequence": dataset["sequence_id"].value_counts().sort_index().to_dict() if "sequence_id" in dataset.columns else dataset["sample"].value_counts().sort_index().to_dict(),
        "unknown_gap_transitions_created": 0,
        "best_pooled_model_by_mae": str(result.pooled_metrics.iloc[0]["model"]),
        "best_pooled_mae_C": float(result.pooled_metrics.iloc[0]["mae_C"]),
        "validation": "leave-one-build-out",
        "target": TARGET_COLUMN,
    }
    (output_dir / "Stage2_Summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    print(json.dumps(summary, indent=2))
    print("\nPooled held-out metrics:")
    print(result.pooled_metrics.to_string(index=False))
    print(f"\nSaved final Stage 2 outputs to: {output_dir}")


if __name__ == "__main__":
    main()
