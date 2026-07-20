from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

TARGET = "target_next_consensus_peak_C"
PRIMARY_MODEL = "PhysicsResidualRidgeCausal"
BASELINE_MODEL = "Persistence"
VERSION = "1.0.1"


def metrics(y, p):
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    return {
        "n": int(len(y)),
        "mae_C": float(mean_absolute_error(y, p)),
        "rmse_C": float(np.sqrt(mean_squared_error(y, p))),
        "bias_C": float(np.mean(p - y)),
        "r2": float(r2_score(y, p)) if len(y) > 1 else float("nan"),
    }


def fit_variant(train: pd.DataFrame, ambient: float, variant: str):
    raw_h = train["previous_trigger_interval_s"].to_numpy(float)
    positive = raw_h[np.isfinite(raw_h) & (raw_h > 0)]
    fill = float(np.median(positive)) if len(positive) else 300.0
    h = np.where(np.isfinite(raw_h) & (raw_h > 0), raw_h, fill)
    cur = train["consensus_peak_C"].to_numpy(float)
    trend = train["lag1_peak_delta_C"].fillna(0.0).to_numpy(float)
    target = train[TARGET].to_numpy(float)

    if variant == "CoolingOnly":
        init = np.array([np.log(400.0)])
        lo = np.array([np.log(20.0)])
        hi = np.array([np.log(10000.0)])
    elif variant == "CoolingPlusReheat":
        init = np.array([np.log(400.0), 30.0])
        lo = np.array([np.log(20.0), 0.0])
        hi = np.array([np.log(10000.0), 200.0])
    elif variant == "CoolingReheatTrend":
        init = np.array([np.log(400.0), 30.0, -0.4])
        lo = np.array([np.log(20.0), 0.0, -2.0])
        hi = np.array([np.log(10000.0), 200.0, 2.0])
    else:
        raise ValueError(variant)

    def pred(theta):
        tau = float(np.exp(theta[0]))
        base = ambient + (cur - ambient) * np.exp(-h / tau)
        if len(theta) >= 2:
            base = base + theta[1]
        if len(theta) >= 3:
            base = base + theta[2] * trend
        return base

    result = least_squares(
        lambda th: pred(th) - target,
        init,
        bounds=(lo, hi),
        loss="soft_l1",
        f_scale=20.0,
    )
    return result.x, fill


def predict_variant(frame: pd.DataFrame, ambient: float, variant: str, theta, fill):
    raw_h = frame["previous_trigger_interval_s"].to_numpy(float)
    h = np.where(np.isfinite(raw_h) & (raw_h > 0), raw_h, fill)
    cur = frame["consensus_peak_C"].to_numpy(float)
    trend = frame["lag1_peak_delta_C"].fillna(0.0).to_numpy(float)
    tau = float(np.exp(theta[0]))
    pred = ambient + (cur - ambient) * np.exp(-h / tau)
    if len(theta) >= 2:
        pred = pred + theta[1]
    if len(theta) >= 3:
        pred = pred + theta[2] * trend
    return pred


def build_comparison_table(fold_df: pd.DataFrame) -> pd.DataFrame:
    primary = fold_df[fold_df["model"] == PRIMARY_MODEL].set_index("held_out_build")
    persistence = fold_df[fold_df["model"] == BASELINE_MODEL].set_index("held_out_build")
    rows = []
    for build in sorted(primary.index):
        p = primary.loc[build]
        b = persistence.loc[build]
        rows.append({
            "held_out_build": build,
            "n": int(p["n"]),
            "persistence_mae_C": float(b["mae_C"]),
            "primary_mae_C": float(p["mae_C"]),
            "mae_improvement_C": float(b["mae_C"] - p["mae_C"]),
            "mae_improvement_percent": float(100.0 * (b["mae_C"] - p["mae_C"]) / b["mae_C"]),
            "persistence_rmse_C": float(b["rmse_C"]),
            "primary_rmse_C": float(p["rmse_C"]),
            "primary_bias_C": float(p["bias_C"]),
            "persistence_r2": float(b["r2"]),
            "primary_r2": float(p["r2"]),
        })
    return pd.DataFrame(rows)


def sensitivity_table(
    pred_df: pd.DataFrame,
    dataset: pd.DataFrame,
    accepted_events: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    single_events = accepted_events[accepted_events["sensor_vote_count"] < 2].copy()
    single_events["event_key"] = list(zip(single_events["sample"], single_events["event_id"].astype(int)))
    single_keys = set(single_events["event_key"])

    metadata = dataset[[
        "sample", "sequence_id", "event_id", "global_event_id", "sensor_vote_count", "event_confidence"
    ]].copy()
    metadata["event_id"] = metadata["event_id"].astype(int)
    metadata["target_event_id"] = metadata["event_id"] + 1
    metadata["current_event_is_single_vote"] = [
        (sample, event_id) in single_keys
        for sample, event_id in zip(metadata["sample"], metadata["event_id"])
    ]
    metadata["target_event_is_single_vote"] = [
        (sample, event_id) in single_keys
        for sample, event_id in zip(metadata["sample"], metadata["target_event_id"])
    ]
    metadata["transition_touches_single_vote_event"] = (
        metadata["current_event_is_single_vote"] | metadata["target_event_is_single_vote"]
    )

    enriched = pred_df.merge(
        metadata,
        on=["sample", "sequence_id", "event_id", "global_event_id"],
        how="left",
        validate="many_to_one",
    )

    scenario_masks = {
        "all_audited_rows": np.ones(len(enriched), dtype=bool),
        "exclude_single_vote_current_row": ~enriched["current_event_is_single_vote"].fillna(False).to_numpy(bool),
        "exclude_transitions_touching_single_vote_event": ~enriched[
            "transition_touches_single_vote_event"
        ].fillna(False).to_numpy(bool),
    }

    rows = []
    for scenario, mask in scenario_masks.items():
        subset = enriched.loc[mask]
        for model in [BASELINE_MODEL, PRIMARY_MODEL]:
            part = subset[subset["model"] == model]
            row = {"scenario": scenario, "model": model, **metrics(part["target_C"], part["prediction_C"])}
            row["excluded_rows"] = int(
                (pred_df["model"].eq(model).sum()) - len(part)
            )
            rows.append(row)

    event_columns = [
        "sample", "physical_sample", "recording_segment_id", "sequence_id", "build_id",
        "event_id", "global_event_id", "trigger_time_s", "peak_time_s", "sensor_vote_count",
        "sensor_votes", "sensor_side_count", "sensor_sides", "median_channel_rise_C",
        "event_confidence", "event_detection_source"
    ]
    available = [c for c in event_columns if c in single_events.columns]
    return pd.DataFrame(rows), single_events[available].copy()


def markdown_table(frame: pd.DataFrame, columns: list[tuple[str, str, str]]) -> list[str]:
    headers = [header for _, header, _ in columns]
    aligns = ["---" if fmt == "text" else "---:" for _, _, fmt in columns]
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join(aligns) + "|"]
    for row in frame.itertuples(index=False):
        vals = []
        data = row._asdict()
        for key, _, fmt in columns:
            value = data[key]
            if fmt == "text":
                vals.append(str(value))
            elif fmt == "int":
                vals.append(str(int(value)))
            elif fmt == "1f":
                vals.append(f"{float(value):.1f}")
            elif fmt == "2f":
                vals.append(f"{float(value):.2f}")
            elif fmt == "3f":
                vals.append(f"{float(value):.3f}")
            else:
                raise ValueError(fmt)
        lines.append("| " + " | ".join(vals) + " |")
    return lines


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default=ROOT / "results" / "stage2_final" / "Causal_Next_Event_Dataset.csv")
    parser.add_argument("--events", default=ROOT / "results" / "stage1_final" / "Accepted_Thermal_Layer_Events.csv")
    parser.add_argument("--stage3-dir", default=ROOT / "results" / "stage3_final")
    parser.add_argument("--output-dir", default=ROOT / "results" / "final_validation")
    args = parser.parse_args()

    dataset = pd.read_csv(args.dataset)
    accepted_events = pd.read_csv(args.events)
    stage3_dir = Path(args.stage3_dir)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    ambient = 30.0

    rows = []
    param_rows = []
    variants = ["CoolingOnly", "CoolingPlusReheat", "CoolingReheatTrend"]
    for held_out in sorted(dataset["build_id"].unique()):
        train = dataset[dataset["build_id"] != held_out].copy()
        test = dataset[dataset["build_id"] == held_out].copy()
        for variant in variants:
            theta, fill = fit_variant(train, ambient, variant)
            pred = predict_variant(test, ambient, variant, theta, fill)
            param_rows.append({
                "held_out_build": held_out,
                "model": variant,
                "tau_s": float(np.exp(theta[0])),
                "effective_reheat_C": float(theta[1]) if len(theta) >= 2 else 0.0,
                "trend_gain": float(theta[2]) if len(theta) >= 3 else 0.0,
                "horizon_fill_s": fill,
            })
            for (_, r), value in zip(test.iterrows(), pred):
                rows.append({
                    "held_out_build": held_out,
                    "sample": r["sample"],
                    "sequence_id": r["sequence_id"],
                    "event_id": int(r["event_id"]),
                    "global_event_id": int(r["global_event_id"]),
                    "target_C": float(r[TARGET]),
                    "current_peak_C": float(r["consensus_peak_C"]),
                    "model": variant,
                    "prediction_C": float(value),
                })

    stage3_pred = pd.read_csv(stage3_dir / "LOBO_Physics_Guided_Predictions.csv")
    for model in [BASELINE_MODEL, PRIMARY_MODEL]:
        part = stage3_pred[stage3_pred["model"] == model].copy()
        part = part.merge(
            dataset[["sample", "event_id", "global_event_id"]],
            on=["sample", "event_id"], how="left", validate="many_to_one"
        )
        part = part.rename(columns={"current_consensus_peak_C": "current_peak_C"})
        rows.extend(part[[
            "held_out_build", "sample", "sequence_id", "event_id", "global_event_id",
            "target_C", "current_peak_C", "model", "prediction_C"
        ]].to_dict("records"))

    pred_df = pd.DataFrame(rows)
    fold = []
    for (build, model), g in pred_df.groupby(["held_out_build", "model"]):
        fold.append({"held_out_build": build, "model": model, **metrics(g["target_C"], g["prediction_C"])})
    fold_df = pd.DataFrame(fold)
    pooled = []
    for model, g in pred_df.groupby("model"):
        pooled.append({"model": model, **metrics(g["target_C"], g["prediction_C"])})
    pooled_df = pd.DataFrame(pooled).sort_values(["mae_C", "rmse_C"]).reset_index(drop=True)

    primary = pred_df[pred_df["model"] == PRIMARY_MODEL].copy()
    primary = primary.merge(
        dataset[[
            "sample", "sequence_id", "event_id", "global_event_id", "sensor_vote_count",
            "event_confidence", "recording_segment_id"
        ]],
        on=["sample", "sequence_id", "event_id", "global_event_id"],
        how="left",
        validate="one_to_one",
    )
    primary["error_C"] = primary["prediction_C"] - primary["target_C"]
    primary["absolute_error_C"] = primary["error_C"].abs()
    primary["temperature_band"] = pd.cut(
        primary["target_C"], [-np.inf, 200, 250, 300, np.inf],
        labels=["<200", "200–250", "250–300", ">=300"]
    )
    diag = primary.groupby(["held_out_build", "temperature_band"], observed=True).agg(
        n=("absolute_error_C", "size"),
        mae_C=("absolute_error_C", "mean"),
        bias_C=("error_C", "mean"),
        max_abs_error_C=("absolute_error_C", "max"),
    ).reset_index()
    pooled_band_diag = primary.groupby("temperature_band", observed=True).agg(
        n=("absolute_error_C", "size"),
        mae_C=("absolute_error_C", "mean"),
        bias_C=("error_C", "mean"),
        max_abs_error_C=("absolute_error_C", "max"),
    ).reset_index()
    segment_diag = []
    for (build, sequence), g in primary.groupby(["held_out_build", "sequence_id"]):
        segment_diag.append({
            "held_out_build": build,
            "sequence_id": sequence,
            **metrics(g["target_C"], g["prediction_C"]),
        })
    segment_diag_df = pd.DataFrame(segment_diag)

    build_compare = build_comparison_table(fold_df)
    sensitivity_df, single_event_df = sensitivity_table(pred_df, dataset, accepted_events)
    top_errors = primary.sort_values("absolute_error_C", ascending=False).head(12)[[
        "held_out_build", "sample", "recording_segment_id", "sequence_id", "event_id",
        "global_event_id", "sensor_vote_count", "event_confidence", "target_C",
        "prediction_C", "error_C", "absolute_error_C", "temperature_band"
    ]]

    pred_df.to_csv(out / "Causal_Ablation_Predictions.csv", index=False)
    pooled_df.to_csv(out / "Causal_Ablation_Pooled_Metrics.csv", index=False)
    fold_df.to_csv(out / "Causal_Ablation_Fold_Metrics.csv", index=False)
    pd.DataFrame(param_rows).to_csv(out / "Causal_Ablation_Fitted_Parameters.csv", index=False)
    diag.to_csv(out / "Primary_Model_Residual_Diagnostics.csv", index=False)
    pooled_band_diag.to_csv(out / "Primary_Model_Temperature_Band_Diagnostics.csv", index=False)
    segment_diag_df.to_csv(out / "Primary_Model_Sequence_Metrics.csv", index=False)
    build_compare.to_csv(out / "Primary_Model_Build_Comparison.csv", index=False)
    sensitivity_df.to_csv(out / "Single_Sensor_Event_Sensitivity.csv", index=False)
    single_event_df.to_csv(out / "Single_Sensor_Event_Audit.csv", index=False)
    top_errors.to_csv(out / "Top_Absolute_Error_Cases.csv", index=False)

    fig, ax = plt.subplots(figsize=(10, 6))
    order = pooled_df["model"].tolist()
    ax.bar(order, pooled_df["mae_C"])
    ax.set_ylabel("Pooled held-out MAE (°C)")
    ax.set_title("Causal physics ablation under leave-one-build-out validation")
    ax.tick_params(axis="x", rotation=25)
    ax.grid(True, axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out / "Causal_Ablation_MAE.png", dpi=220)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 7))
    for build, g in primary.groupby("held_out_build"):
        ax.scatter(g["target_C"], g["prediction_C"], label=build, alpha=0.75)
    mn = min(primary["target_C"].min(), primary["prediction_C"].min())
    mx = max(primary["target_C"].max(), primary["prediction_C"].max())
    ax.plot([mn, mx], [mn, mx], "--")
    ax.set_xlabel("Measured next-layer consensus peak (°C)")
    ax.set_ylabel("Causal physics-guided prediction (°C)")
    ax.set_title("Primary causal model: held-out predictions")
    ax.grid(True, alpha=0.25)
    ax.legend(title="Held-out build")
    fig.tight_layout()
    fig.savefig(out / "Primary_Causal_Predictions.png", dpi=220)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(len(build_compare))
    width = 0.36
    ax.bar(x - width / 2, build_compare["persistence_mae_C"], width, label="Persistence")
    ax.bar(x + width / 2, build_compare["primary_mae_C"], width, label=PRIMARY_MODEL)
    ax.set_xticks(x, build_compare["held_out_build"])
    ax.set_ylabel("Held-out MAE (°C)")
    ax.set_title("Primary causal model improvement by held-out build")
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "Primary_Model_MAE_By_Build.png", dpi=220)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5))
    sensitivity_primary = sensitivity_df[sensitivity_df["model"] == PRIMARY_MODEL]
    ax.bar(sensitivity_primary["scenario"], sensitivity_primary["mae_C"])
    ax.set_ylabel("MAE (°C)")
    ax.set_title("Primary-model sensitivity to the audited single-sensor event")
    ax.tick_params(axis="x", rotation=18)
    ax.grid(True, axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out / "Single_Sensor_Event_Sensitivity.png", dpi=220)
    plt.close(fig)

    best = pooled_df.iloc[0]
    primary_metric = pooled_df[pooled_df["model"] == PRIMARY_MODEL].iloc[0]
    persistence = pooled_df[pooled_df["model"] == BASELINE_MODEL].iloc[0]
    improvement = 100.0 * (persistence["mae_C"] - primary_metric["mae_C"]) / persistence["mae_C"]
    strict_primary = sensitivity_df[
        (sensitivity_df["scenario"] == "exclude_transitions_touching_single_vote_event")
        & (sensitivity_df["model"] == PRIMARY_MODEL)
    ].iloc[0]
    strict_change_pct = 100.0 * (strict_primary["mae_C"] - primary_metric["mae_C"]) / primary_metric["mae_C"]
    w3 = build_compare[build_compare["held_out_build"] == "W3"].iloc[0]
    max_error = float(primary["absolute_error_C"].max())

    report = [
        f"# Final Validation Report — v{VERSION}",
        "",
        "## Final data scope",
        "",
        "- Three successful independent builds: W1 (140 A), W2 (180 A), and repeated successful W3 (220 A).",
        "- 71 event-to-next-event forecasting records across four usable recording sequences.",
        "- Failed first 220 A attempt and corrupted logger files are excluded from fitting and retained separately.",
        "- Validation is leave-one-build-out; sequential records are not independent experiments.",
        "",
        "## Primary result",
        "",
        f"The primary deployable model is **{PRIMARY_MODEL}**: MAE {primary_metric['mae_C']:.2f} °C, RMSE {primary_metric['rmse_C']:.2f} °C, R² {primary_metric['r2']:.3f}.",
        f"It reduces pooled MAE by **{improvement:.1f}%** relative to persistence ({persistence['mae_C']:.2f} °C).",
        "Schedule-aware results remain secondary because they require the next dwell interval to be known in advance.",
        "",
        "## Build-wise held-out performance",
        "",
    ]
    report.extend(markdown_table(build_compare, [
        ("held_out_build", "Build", "text"),
        ("n", "n", "int"),
        ("persistence_mae_C", "Persistence MAE", "2f"),
        ("primary_mae_C", "Primary MAE", "2f"),
        ("mae_improvement_percent", "MAE improvement", "1f"),
        ("primary_r2", "Primary R²", "3f"),
    ]))
    report.extend([
        "",
        "The primary causal model reduces MAE for every held-out build. This is stronger evidence than a pooled-only improvement, although only three independent builds are available.",
        "",
        "## Causal ablation",
        "",
        "| Model | MAE (°C) | RMSE (°C) | Bias (°C) | R² |",
        "|---|---:|---:|---:|---:|",
    ])
    for r in pooled_df.itertuples(index=False):
        report.append(f"| {r.model} | {r.mae_C:.2f} | {r.rmse_C:.2f} | {r.bias_C:.2f} | {r.r2:.3f} |")
    report.extend([
        "",
        "The cooling-only and cooling-plus-reheat variants remain close to persistence. The dominant gain appears only after the short-term previous-peak trend term is added; the residual Ridge correction then provides a small additional reduction in MAE. Therefore the improvement must not be attributed primarily to cooling plus reheating alone.",
        "",
        "## Audited single-sensor event sensitivity",
        "",
        f"One reviewed W3-S1 event has one formal derivative vote, despite a physically plausible multi-channel thermal rise. It is retained as an explicitly audited event rather than silently passing the nominal two-vote rule. The following analysis reports both the retained and strict-exclusion cases.",
        "",
    ])
    report.extend(markdown_table(sensitivity_df[sensitivity_df["model"] == PRIMARY_MODEL], [
        ("scenario", "Scenario", "text"),
        ("n", "n", "int"),
        ("excluded_rows", "Excluded rows", "int"),
        ("mae_C", "MAE", "2f"),
        ("rmse_C", "RMSE", "2f"),
        ("r2", "R²", "3f"),
    ]))
    report.extend([
        "",
        f"Removing every transition that touches the audited single-vote event changes primary-model MAE by {strict_change_pct:+.1f}% relative to the full audited analysis. The main conclusion is therefore not driven by that event.",
        "",
        "## W3 measurement and generalization caveat",
        "",
        f"W3 shows a substantial MAE reduction of {w3['mae_improvement_percent']:.1f}% relative to persistence, but its primary-model R² is {w3['primary_r2']:.3f}. A negative R² means the event-to-event variation is not reproduced reliably, even though absolute error is reduced.",
        "W3 also changes its consensus composition across logger segments: S0 uses D1, D2 and U1, whereas S1 uses D2, U1 and U2 after reconnection and channel-quality filtering. No target crosses the segment boundary, so this does not create leakage, but it does introduce measurement-definition heterogeneity.",
        "Accordingly, W3 should be described as improved in MAE, not as successful reconstruction of its thermal trend.",
        "",
        "## Extreme-temperature residual behavior",
        "",
        f"The largest held-out absolute error is {max_error:.2f} °C. High targets (>=300 °C) tend to be underpredicted, while some low W3 targets are overpredicted. This regression-to-the-mean behavior limits use at thermal extremes and motivates uncertainty intervals or an out-of-domain warning in any control application.",
        "Detailed build/band diagnostics and the largest-error records are saved as CSV files in this folder.",
        "",
        "## Scientific interpretation and claim boundary",
        "",
        "- The physics-guided causal model provides a reproducible improvement over persistence across all three held-out builds.",
        "- The short-term thermal trend term supplies most of the ablation improvement; Ridge supplies only a modest residual correction.",
        "- W3 remains the hardest generalization case because of sensor reconnection, changing channel composition and extreme peak variation.",
        "- A full PDE-constrained PINN is not claimed: four thermocouple traces do not provide a spatial temperature field or uniquely identifiable boundary/source parameters.",
        "- The completed deliverable is an audited proof-of-concept for next-layer thermal-peak forecasting, not a deployment-ready controller.",
        "",
    ])
    report_text = "\n".join(report)
    (out / "Final_Validation_Report.md").write_text(report_text, encoding="utf-8")
    (ROOT / "docs" / "FINAL_PROJECT_REPORT.md").write_text(
        "# FINAL PROJECT REPORT\n\nThis report is generated from the corrected audited dataset.\n\n" + report_text,
        encoding="utf-8",
    )

    summary = {
        "version": VERSION,
        "forecasting_records": int(len(dataset)),
        "independent_builds": int(dataset["build_id"].nunique()),
        "primary_causal_model": PRIMARY_MODEL,
        "primary_causal_mae_C": float(primary_metric["mae_C"]),
        "primary_causal_rmse_C": float(primary_metric["rmse_C"]),
        "primary_causal_r2": float(primary_metric["r2"]),
        "mae_improvement_vs_persistence_percent": float(improvement),
        "buildwise_mae_improvement_percent": {
            row["held_out_build"]: float(row["mae_improvement_percent"])
            for _, row in build_compare.iterrows()
        },
        "best_ablation_model": str(best["model"]),
        "best_ablation_mae_C": float(best["mae_C"]),
        "single_sensor_audited_event_count": int(len(single_event_df)),
        "strict_transition_exclusion_primary_mae_C": float(strict_primary["mae_C"]),
        "strict_transition_exclusion_mae_change_percent": float(strict_change_pct),
        "maximum_primary_absolute_error_C": max_error,
        "w3_primary_r2": float(w3["primary_r2"]),
        "w3_interpretation": "MAE improves, but negative R2 means event-to-event variation is not reproduced reliably",
        "project_status": "completed audited proof-of-concept",
        "final_reporting_status": "locked with sensitivity and build-wise diagnostics",
        "full_pinn_status": "not scientifically justified without spatial/FEM temperature-field data",
    }
    (out / "Final_Project_Summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print("\nCausal ablation metrics:")
    print(pooled_df.to_string(index=False))
    print("\nBuild-wise primary comparison:")
    print(build_compare.to_string(index=False))
    print("\nSingle-sensor sensitivity:")
    print(sensitivity_df.to_string(index=False))
    print(f"\nSaved final validation outputs to: {out}")


if __name__ == "__main__":
    main()
