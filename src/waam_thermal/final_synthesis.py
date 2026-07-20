from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon


@dataclass(frozen=True)
class FinalSynthesisPaths:
    root: Path
    config: Path
    stage2_metrics: Path
    stage3_metrics: Path
    stage3_fold_metrics: Path
    stage4_2_summary: Path
    stage4_3_summary: Path
    stage4_4_summary: Path
    stage4_5_summary: Path
    stage4_5_fold_metrics: Path
    stage4_5_event_metrics: Path
    stage4_5_predictions: Path
    stage4_5_gate_decisions: Path
    output_dir: Path


def default_paths(root: str | Path) -> FinalSynthesisPaths:
    root_path = Path(root).resolve()
    return FinalSynthesisPaths(
        root=root_path,
        config=root_path / "configs" / "pinn_stage4_6.json",
        stage2_metrics=root_path / "results" / "stage2_final" / "LOBO_Pooled_Metrics.csv",
        stage3_metrics=root_path / "results" / "stage3_final" / "LOBO_Physics_Guided_Pooled_Metrics.csv",
        stage3_fold_metrics=root_path / "results" / "stage3_final" / "LOBO_Physics_Guided_Fold_Metrics.csv",
        stage4_2_summary=root_path / "results" / "stage4_2_sensor_pinn" / "Stage4_2_Summary.json",
        stage4_3_summary=root_path / "results" / "stage4_3_multibuild_pinn" / "Stage4_3_Summary.json",
        stage4_4_summary=root_path / "results" / "stage4_4_fewshot_pinn" / "Stage4_4_Summary.json",
        stage4_5_summary=root_path / "results" / "stage4_5_hybrid_gate" / "Stage4_5_Summary.json",
        stage4_5_fold_metrics=root_path / "results" / "stage4_5_hybrid_gate" / "Hybrid_Fold_Budget_Metrics.csv",
        stage4_5_event_metrics=root_path / "results" / "stage4_5_hybrid_gate" / "Hybrid_Event_Level_Metrics.csv",
        stage4_5_predictions=root_path / "results" / "stage4_5_hybrid_gate" / "Hybrid_Future_Test_Predictions.csv.gz",
        stage4_5_gate_decisions=root_path / "results" / "stage4_5_hybrid_gate" / "Hybrid_Gate_Decisions.csv",
        output_dir=root_path / "results" / "stage4_6_final_synthesis",
    )


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _require(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(f"Required Stage 4.6 input is missing: {path}")


def build_evidence_table(paths: FinalSynthesisPaths, primary_budget: int) -> pd.DataFrame:
    stage2 = pd.read_csv(paths.stage2_metrics).set_index("model")
    stage3 = pd.read_csv(paths.stage3_metrics).set_index("model")
    s42 = _load_json(paths.stage4_2_summary)
    s43 = _load_json(paths.stage4_3_summary)
    s44 = _load_json(paths.stage4_4_summary)
    s45 = _load_json(paths.stage4_5_summary)

    rows: list[dict[str, Any]] = []

    def append(
        stage: str,
        model: str,
        comparison_group: str,
        task: str,
        validation: str,
        mae: float,
        rmse: float | None,
        r2: float | None,
        causal_status: str,
        operational_status: str,
        note: str,
    ) -> None:
        rows.append(
            {
                "stage": stage,
                "model": model,
                "comparison_group": comparison_group,
                "task": task,
                "validation": validation,
                "MAE_C": float(mae),
                "RMSE_C": np.nan if rmse is None else float(rmse),
                "R2": np.nan if r2 is None else float(r2),
                "causal_status": causal_status,
                "operational_status": operational_status,
                "note": note,
            }
        )

    for model in ["Persistence", "MLPDeltaEnsemble"]:
        row = stage2.loc[model]
        append(
            "2",
            model,
            "A_next_event_peak_LOBO",
            "next-event peak temperature",
            "leave-one-complete-build-out; 71 event transitions",
            row.mae_C,
            row.rmse_C,
            row.r2,
            "strictly causal",
            "benchmark",
            "Pure ML did not materially outperform persistence.",
        )

    for model, causal_status, operational_status, note in [
        (
            "PhysicsResidualRidgeCausal",
            "strictly causal",
            "primary next-event model",
            "Recommended when the next dwell interval is not known.",
        ),
        (
            "PhysicsMemoryScheduleAware",
            "schedule-aware",
            "secondary planning model",
            "Lowest peak-forecast MAE, but the next interval must be known before prediction.",
        ),
    ]:
        row = stage3.loc[model]
        append(
            "3",
            model,
            "A_next_event_peak_LOBO",
            "next-event peak temperature",
            "leave-one-complete-build-out; 71 event transitions",
            row.mae_C,
            row.rmse_C,
            row.r2,
            causal_status,
            operational_status,
            note,
        )

    for model, key, status, note in [
        (
            "W2 DataOnly Event Network",
            "data_only_holdout_metrics",
            "within-build comparator",
            "Complete W2 thermal events withheld from supervision.",
        ),
        (
            "W2 Sensor-Constrained PINN",
            "sensor_constrained_PINN_holdout_metrics",
            "exploratory within-build PINN",
            "Trace reconstruction improved modestly, but spatial contours are unvalidated away from sensors.",
        ),
    ]:
        metric = s42[key]
        append(
            "4.2",
            model,
            "B_within_build_trace_W2",
            "full thermocouple trace reconstruction inside W2",
            "four complete W2 events withheld",
            metric["mae_C"],
            metric["rmse_C"],
            metric["r2"],
            "uses event context and sensor coordinates",
            status,
            note,
        )

    for model, mae, status in [
        ("Cross-Build Causal Baseline", s43["pooled_event_balanced_MAE_C"]["causal_baseline"], "cross-build fallback"),
        ("Conditional Multi-Build PINN", s43["pooled_event_balanced_MAE_C"]["conditional_PINN"], "not recommended"),
    ]:
        append(
            "4.3",
            model,
            "C_zero_shot_cross_build_trace",
            "zero-shot trace reconstruction on a new build",
            "leave-one-complete-build-out",
            mae,
            None,
            None,
            "pre-trigger baseline available",
            status,
            "The learned conditional PINN failed to overcome build-level distribution shift.",
        )

    primary44 = s44["primary_pooled_event_balanced_MAE_C"]
    for model, key, status in [
        ("Five-Event Causal Baseline", "CausalBaseline", "mandatory fallback"),
        ("Five-Shot Data Adapter", "FewShotDataAdapter", "not recommended"),
        ("Five-Shot PINN Adapter", "FewShotPINNAdapter", "not recommended alone"),
    ]:
        append(
            "4.4",
            model,
            "D_future_trace_after_5_events",
            "future trace prediction after five early events",
            "other two builds for pretraining; first five held-out-build events for adaptation; later events for test",
            primary44[key],
            None,
            None,
            "chronological early-build adaptation",
            status,
            "Same future-test split as the Stage 4.5 primary comparison.",
        )

    primary45 = s45["primary_pooled_event_balanced_MAE_C"]
    for model, key, status, note in [
        (
            "Five-Event Causal Baseline",
            "CausalBaseline",
            "mandatory fallback",
            "Gate returns exactly to this baseline when early evidence is insufficient.",
        ),
        (
            "Uncertainty-Gated Hybrid",
            "UncertaintyGatedHybrid",
            "best safety-oriented future-trace proof-of-concept",
            "Bounded PINN residual used only when early leave-one-event-out evidence opens the gate.",
        ),
    ]:
        append(
            "4.5",
            model,
            "D_future_trace_after_5_events",
            "future trace prediction after five early events",
            "strict chronological early-build calibration; later events only for test",
            primary45[key],
            None,
            None,
            "causal fallback plus gated correction",
            status,
            note,
        )

    evidence = pd.DataFrame(rows)
    evidence["directly_comparable_only_within_group"] = True
    return evidence


def paired_event_improvement(
    event_metrics: pd.DataFrame,
    primary_budget: int,
    replicates: int,
    seed: int,
    confidence_level: float,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    work = event_metrics.loc[event_metrics["calibration_event_count"].eq(primary_budget)].copy()
    pivot = work.pivot_table(
        index=["heldout_build", "global_event_id"],
        columns="model",
        values="event_MAE_C",
        aggfunc="first",
    ).reset_index()
    required = {"CausalBaseline", "UncertaintyGatedHybrid"}
    missing = required.difference(pivot.columns)
    if missing:
        raise ValueError(f"Missing paired event metrics for: {sorted(missing)}")
    pivot["hybrid_improvement_C"] = pivot["CausalBaseline"] - pivot["UncertaintyGatedHybrid"]
    pivot["outcome"] = np.select(
        [pivot["hybrid_improvement_C"] > 1e-12, pivot["hybrid_improvement_C"] < -1e-12],
        ["improved", "worsened"],
        default="tie",
    )

    build_rows: list[dict[str, Any]] = []
    for build, frame in pivot.groupby("heldout_build", sort=True):
        build_rows.append(
            {
                "heldout_build": build,
                "n_future_events": int(len(frame)),
                "mean_event_MAE_improvement_C": float(frame["hybrid_improvement_C"].mean()),
                "median_event_MAE_improvement_C": float(frame["hybrid_improvement_C"].median()),
                "fraction_events_improved": float(frame["outcome"].eq("improved").mean()),
                "fraction_events_worsened": float(frame["outcome"].eq("worsened").mean()),
                "fraction_events_tied": float(frame["outcome"].eq("tie").mean()),
            }
        )
    build_summary = pd.DataFrame(build_rows)

    rng = np.random.default_rng(seed)
    builds = np.asarray(sorted(pivot["heldout_build"].unique()))
    bootstrap = np.empty(replicates, dtype=float)
    for index in range(replicates):
        sampled_builds = rng.choice(builds, size=len(builds), replace=True)
        sampled_build_means: list[float] = []
        for build in sampled_builds:
            values = pivot.loc[pivot["heldout_build"].eq(build), "hybrid_improvement_C"].to_numpy()
            sampled_values = rng.choice(values, size=len(values), replace=True)
            sampled_build_means.append(float(np.mean(sampled_values)))
        bootstrap[index] = float(np.mean(sampled_build_means))

    alpha = 1.0 - confidence_level
    nonzero = pivot.loc[pivot["hybrid_improvement_C"].abs().gt(1e-12), "hybrid_improvement_C"]
    if len(nonzero) > 0:
        wilcoxon_result = wilcoxon(nonzero, alternative="greater", zero_method="wilcox")
        wilcoxon_statistic = float(wilcoxon_result.statistic)
        wilcoxon_pvalue = float(wilcoxon_result.pvalue)
    else:
        wilcoxon_statistic = 0.0
        wilcoxon_pvalue = 1.0

    summary = {
        "n_future_events": int(len(pivot)),
        "independent_builds": int(len(builds)),
        "mean_event_MAE_improvement_C": float(pivot["hybrid_improvement_C"].mean()),
        "median_event_MAE_improvement_C": float(pivot["hybrid_improvement_C"].median()),
        "fraction_events_improved": float(pivot["outcome"].eq("improved").mean()),
        "fraction_events_worsened": float(pivot["outcome"].eq("worsened").mean()),
        "fraction_events_tied": float(pivot["outcome"].eq("tie").mean()),
        "hierarchical_bootstrap_replicates": int(replicates),
        "hierarchical_bootstrap_mean_improvement_C": float(np.mean(bootstrap)),
        "hierarchical_bootstrap_CI_C": [
            float(np.quantile(bootstrap, alpha / 2.0)),
            float(np.quantile(bootstrap, 1.0 - alpha / 2.0)),
        ],
        "hierarchical_bootstrap_probability_improvement_positive": float(np.mean(bootstrap > 0.0)),
        "paired_wilcoxon_one_sided_statistic_excluding_ties": wilcoxon_statistic,
        "paired_wilcoxon_one_sided_pvalue_excluding_ties": wilcoxon_pvalue,
        "primary_inference": "not_conclusive_at_build_cluster_level"
        if np.quantile(bootstrap, alpha / 2.0) <= 0.0
        else "positive_cluster_bootstrap_interval",
    }
    return pivot, {"by_build": build_summary.to_dict(orient="records"), "pooled": summary}


def uncertainty_audit(
    predictions: pd.DataFrame,
    primary_budget: int,
    nominal_coverage: float,
    width_warning_C: float,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    work = predictions.loc[
        predictions["calibration_event_count"].eq(primary_budget)
        & predictions["model"].eq("UncertaintyGatedHybrid")
    ].copy()
    if work.empty:
        raise ValueError("No Stage 4.5 primary-budget hybrid predictions were found.")
    required = {"prediction_lower_C", "prediction_upper_C", "interval_covered"}
    missing = required.difference(work.columns)
    if missing:
        raise ValueError(f"Prediction interval columns missing: {sorted(missing)}")
    work["interval_width_C"] = work["prediction_upper_C"] - work["prediction_lower_C"]
    work["interval_covered"] = work["interval_covered"].astype(bool)

    event = (
        work.groupby(["heldout_build", "global_event_id"], sort=True)
        .agg(
            event_interval_coverage=("interval_covered", "mean"),
            mean_interval_width_C=("interval_width_C", "mean"),
            event_MAE_C=("absolute_error_C", "mean"),
            rows=("temperature_C", "size"),
        )
        .reset_index()
    )

    rows: list[dict[str, Any]] = []
    for build, frame in work.groupby("heldout_build", sort=True):
        event_frame = event.loc[event["heldout_build"].eq(build)]
        event_balanced_mae = float(event_frame["event_MAE_C"].mean())
        mean_width = float(frame["interval_width_C"].mean())
        rows.append(
            {
                "heldout_build": build,
                "n_events": int(event_frame["global_event_id"].nunique()),
                "pointwise_coverage": float(frame["interval_covered"].mean()),
                "event_balanced_coverage": float(event_frame["event_interval_coverage"].mean()),
                "coverage_gap_vs_nominal": float(event_frame["event_interval_coverage"].mean() - nominal_coverage),
                "mean_interval_width_C": mean_width,
                "event_balanced_MAE_C": event_balanced_mae,
                "width_to_twice_MAE_ratio": float(mean_width / max(2.0 * event_balanced_mae, 1e-12)),
                "minimum_event_coverage": float(event_frame["event_interval_coverage"].min()),
                "median_event_coverage": float(event_frame["event_interval_coverage"].median()),
                "sharpness_warning": bool(mean_width > width_warning_C),
            }
        )
    by_build = pd.DataFrame(rows)

    pooled_mae = float(event["event_MAE_C"].mean())
    pooled_width = float(work["interval_width_C"].mean())
    pooled_coverage = float(event["event_interval_coverage"].mean())
    pooled = {
        "nominal_coverage": float(nominal_coverage),
        "pointwise_coverage": float(work["interval_covered"].mean()),
        "event_balanced_coverage": pooled_coverage,
        "coverage_gap_vs_nominal": float(pooled_coverage - nominal_coverage),
        "mean_interval_width_C": pooled_width,
        "event_balanced_MAE_C": pooled_mae,
        "width_to_twice_MAE_ratio": float(pooled_width / max(2.0 * pooled_mae, 1e-12)),
        "independent_builds": int(work["heldout_build"].nunique()),
        "future_events": int(event.shape[0]),
        "deployment_ready": False,
        "reason": "coverage is conservative but intervals are too wide and only three independent builds are available",
    }
    return by_build, event, pooled


def build_selection_table(evidence: pd.DataFrame) -> pd.DataFrame:
    def mae(model: str, group: str) -> float:
        row = evidence.loc[evidence["model"].eq(model) & evidence["comparison_group"].eq(group)]
        if len(row) != 1:
            raise ValueError(f"Expected one evidence row for {model!r} in {group!r}.")
        return float(row.iloc[0]["MAE_C"])

    rows = [
        {
            "use_case": "Predict the next layer/event peak before the next deposition",
            "recommended_model": "PhysicsResidualRidgeCausal",
            "required_information": "past and current thermocouple/event history; no future dwell required",
            "reference_MAE_C": mae("PhysicsResidualRidgeCausal", "A_next_event_peak_LOBO"),
            "validation": "leave-one-complete-build-out across three builds",
            "decision": "primary locked model",
        },
        {
            "use_case": "Plan the next peak when the next dwell interval is already known",
            "recommended_model": "PhysicsMemoryScheduleAware",
            "required_information": "same causal history plus known next deposition interval",
            "reference_MAE_C": mae("PhysicsMemoryScheduleAware", "A_next_event_peak_LOBO"),
            "validation": "leave-one-complete-build-out across three builds",
            "decision": "secondary; report separately from causal results",
        },
        {
            "use_case": "Reconstruct withheld thermal traces within an already observed W2 build",
            "recommended_model": "W2 Sensor-Constrained PINN",
            "required_information": "event timing, process inputs, thermocouple coordinates and same-build training events",
            "reference_MAE_C": mae("W2 Sensor-Constrained PINN", "B_within_build_trace_W2"),
            "validation": "four complete W2 events withheld",
            "decision": "research reconstruction only; spatial field remains unvalidated",
        },
        {
            "use_case": "Predict later thermal traces of a new build after five early events",
            "recommended_model": "Uncertainty-Gated Hybrid with mandatory causal fallback",
            "required_information": "first five chronological events of the new build plus pretrained cross-build PINN",
            "reference_MAE_C": mae("Uncertainty-Gated Hybrid", "D_future_trace_after_5_events"),
            "validation": "strict future-event testing on three held-out builds",
            "decision": "best safety-oriented proof-of-concept; not deployment-ready",
        },
        {
            "use_case": "Generate a validated full 2D/3D temperature field away from sensors",
            "recommended_model": "None with current evidence",
            "required_information": "independent spatial temperature or numerical nodal-field validation",
            "reference_MAE_C": np.nan,
            "validation": "not available",
            "decision": "claim prohibited",
        },
    ]
    return pd.DataFrame(rows)


def _save_bar_chart(frame: pd.DataFrame, label: str, value: str, title: str, output: Path) -> None:
    figure, axis = plt.subplots(figsize=(10.5, 5.8))
    axis.bar(frame[label].astype(str), frame[value].astype(float))
    axis.set_ylabel("MAE (°C)")
    axis.set_title(title)
    axis.tick_params(axis="x", rotation=22)
    axis.grid(axis="y", alpha=0.25)
    for index, number in enumerate(frame[value].astype(float)):
        axis.text(index, number, f"{number:.2f}", ha="center", va="bottom")
    figure.tight_layout()
    figure.savefig(output, dpi=240, bbox_inches="tight")
    plt.close(figure)


def _save_uncertainty_chart(by_build: pd.DataFrame, pooled: dict[str, Any], output: Path) -> None:
    plot = pd.concat(
        [
            by_build[["heldout_build", "event_balanced_coverage", "mean_interval_width_C"]].rename(
                columns={"heldout_build": "group"}
            ),
            pd.DataFrame(
                [
                    {
                        "group": "Pooled",
                        "event_balanced_coverage": pooled["event_balanced_coverage"],
                        "mean_interval_width_C": pooled["mean_interval_width_C"],
                    }
                ]
            ),
        ],
        ignore_index=True,
    )
    figure, axis = plt.subplots(figsize=(8.5, 6.0))
    axis.scatter(plot["mean_interval_width_C"], plot["event_balanced_coverage"], s=90)
    for row in plot.itertuples():
        axis.annotate(str(row.group), (row.mean_interval_width_C, row.event_balanced_coverage), xytext=(6, 6), textcoords="offset points")
    axis.axhline(0.90, linestyle="--", linewidth=1.2)
    axis.set_xlabel("Mean 90% interval width (°C)")
    axis.set_ylabel("Event-balanced empirical coverage")
    axis.set_ylim(0.85, 1.01)
    axis.set_title("Stage 4.6 uncertainty audit: conservative coverage versus sharpness")
    axis.grid(alpha=0.25)
    figure.tight_layout()
    figure.savefig(output, dpi=240, bbox_inches="tight")
    plt.close(figure)


def _save_event_improvement_chart(paired: pd.DataFrame, output: Path) -> None:
    ordered = paired.sort_values(["heldout_build", "global_event_id"]).reset_index(drop=True)
    figure, axis = plt.subplots(figsize=(11.0, 5.8))
    axis.plot(np.arange(len(ordered)), ordered["hybrid_improvement_C"], marker="o", linewidth=1.0, markersize=3)
    axis.axhline(0.0, linestyle="--", linewidth=1.2)
    boundaries = ordered.groupby("heldout_build", sort=True).size().cumsum().to_numpy()[:-1]
    for boundary in boundaries:
        axis.axvline(boundary - 0.5, linestyle=":", linewidth=1.0)
    axis.set_xlabel("Future event, grouped by held-out build")
    axis.set_ylabel("Baseline MAE − hybrid MAE (°C)")
    axis.set_title("Paired future-event change from the uncertainty-gated hybrid")
    axis.grid(axis="y", alpha=0.25)
    figure.tight_layout()
    figure.savefig(output, dpi=240, bbox_inches="tight")
    plt.close(figure)


def _write_markdown_table(frame: pd.DataFrame, columns: list[str]) -> list[str]:
    use = frame[columns].copy()
    headers = [str(column) for column in columns]
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    for row in use.itertuples(index=False, name=None):
        values: list[str] = []
        for value in row:
            if isinstance(value, (float, np.floating)):
                values.append("" if np.isnan(value) else f"{float(value):.3f}")
            else:
                values.append(str(value))
        lines.append("| " + " | ".join(values) + " |")
    return lines


def run_stage4_6(root: str | Path) -> dict[str, Any]:
    paths = default_paths(root)
    required = [
        paths.config,
        paths.stage2_metrics,
        paths.stage3_metrics,
        paths.stage4_2_summary,
        paths.stage4_3_summary,
        paths.stage4_4_summary,
        paths.stage4_5_summary,
        paths.stage4_5_fold_metrics,
        paths.stage4_5_event_metrics,
        paths.stage4_5_predictions,
        paths.stage4_5_gate_decisions,
    ]
    for path in required:
        _require(path)
    paths.output_dir.mkdir(parents=True, exist_ok=True)

    config = _load_json(paths.config)
    primary_budget = int(config["primary_calibration_event_budget"])
    evidence = build_evidence_table(paths, primary_budget)
    evidence.to_csv(paths.output_dir / "Final_CrossStage_Evidence_Table.csv", index=False)

    selection = build_selection_table(evidence)
    selection.to_csv(paths.output_dir / "Final_Model_Selection_Table.csv", index=False)

    event_metrics = pd.read_csv(paths.stage4_5_event_metrics)
    paired, paired_summary = paired_event_improvement(
        event_metrics,
        primary_budget,
        int(config["bootstrap"]["replicates"]),
        int(config["bootstrap"]["seed"]),
        float(config["bootstrap"]["confidence_level"]),
    )
    paired.to_csv(paths.output_dir / "Final_Paired_Event_Improvement.csv", index=False)
    pd.DataFrame(paired_summary["by_build"]).to_csv(
        paths.output_dir / "Final_Paired_Improvement_ByBuild.csv", index=False
    )

    predictions = pd.read_csv(paths.stage4_5_predictions, low_memory=False)
    uncertainty_by_build, uncertainty_event, uncertainty_pooled = uncertainty_audit(
        predictions,
        primary_budget,
        float(config["nominal_interval_coverage"]),
        float(config["decision_rules"]["interval_mean_width_warning_C"]),
    )
    uncertainty_by_build.to_csv(paths.output_dir / "Final_Uncertainty_Audit_ByBuild.csv", index=False)
    uncertainty_event.to_csv(paths.output_dir / "Final_Uncertainty_Audit_ByEvent.csv", index=False)

    next_event = evidence.loc[evidence["comparison_group"].eq("A_next_event_peak_LOBO")].copy()
    next_event = next_event.loc[next_event["model"].isin(["Persistence", "MLPDeltaEnsemble", "PhysicsResidualRidgeCausal", "PhysicsMemoryScheduleAware"])]
    _save_bar_chart(
        next_event,
        "model",
        "MAE_C",
        "Comparable next-event peak forecasting under LOBO",
        paths.output_dir / "Final_NextEvent_Peak_Model_Comparison.png",
    )

    future_trace = evidence.loc[
        evidence["comparison_group"].eq("D_future_trace_after_5_events")
        & evidence["model"].isin(
            [
                "Five-Event Causal Baseline",
                "Five-Shot Data Adapter",
                "Five-Shot PINN Adapter",
                "Uncertainty-Gated Hybrid",
            ]
        )
    ].drop_duplicates(subset=["model"], keep="last")
    order = ["Five-Event Causal Baseline", "Five-Shot Data Adapter", "Five-Shot PINN Adapter", "Uncertainty-Gated Hybrid"]
    future_trace["_order"] = future_trace["model"].map({name: index for index, name in enumerate(order)})
    future_trace = future_trace.sort_values("_order")
    _save_bar_chart(
        future_trace,
        "model",
        "MAE_C",
        "Future-trace prediction after five chronological calibration events",
        paths.output_dir / "Final_FiveEvent_Trace_Model_Comparison.png",
    )
    _save_uncertainty_chart(
        uncertainty_by_build,
        uncertainty_pooled,
        paths.output_dir / "Final_Uncertainty_Coverage_vs_Width.png",
    )
    _save_event_improvement_chart(
        paired,
        paths.output_dir / "Final_Paired_Event_Improvement.png",
    )

    stage3 = _load_json(paths.root / "results" / "stage3_final" / "Stage3_Summary.json")
    stage4_2 = _load_json(paths.stage4_2_summary)
    stage4_5 = _load_json(paths.stage4_5_summary)
    bootstrap_ci = paired_summary["pooled"]["hierarchical_bootstrap_CI_C"]

    summary = {
        "stage": "4.6",
        "status": "completed_final_project_lock",
        "project_version": "1.5.0",
        "independent_successful_builds": 3,
        "final_model_decisions": {
            "primary_next_event_peak_model": {
                "model": "PhysicsResidualRidgeCausal",
                "LOBO_MAE_C": float(stage3["best_causal_mae_C"]),
                "reason": "best strictly causal next-event model and lower MAE than persistence on every held-out build",
            },
            "secondary_schedule_known_peak_model": {
                "model": "PhysicsMemoryScheduleAware",
                "LOBO_MAE_C": float(stage3["best_overall_mae_C"]),
                "reason": "lowest peak-forecast MAE but requires the future schedule interval",
            },
            "within_build_PINN": {
                "model": "W2 Sensor-Constrained PINN",
                "heldout_event_MAE_C": float(stage4_2["sensor_constrained_PINN_holdout_metrics"]["mae_C"]),
                "status": "exploratory reconstruction; no validated spatial-field claim",
            },
            "new_build_after_five_events": {
                "model": "Uncertainty-Gated Hybrid with causal fallback",
                "event_balanced_MAE_C": float(stage4_5["primary_pooled_event_balanced_MAE_C"]["UncertaintyGatedHybrid"]),
                "baseline_MAE_C": float(stage4_5["primary_pooled_event_balanced_MAE_C"]["CausalBaseline"]),
                "relative_improvement_percent": float(stage4_5["primary_hybrid_change_vs_causal_baseline_percent"]),
                "status": "best safety-oriented proof-of-concept; not statistically conclusive or deployment-ready",
            },
        },
        "paired_hybrid_evidence": paired_summary["pooled"],
        "uncertainty_audit": uncertainty_pooled,
        "claim_boundary": config["scientific_scope"],
        "locked_conclusion": (
            "The causal physics-guided next-event model is the final primary forecasting model. "
            "The PINN is supported for within-build sensor-constrained reconstruction, while cross-build use must remain behind a causal fallback gate. "
            "The Stage 4.5 hybrid provides a small pooled improvement, but its build-cluster bootstrap interval includes zero and its intervals are too wide for deployment."
        ),
        "project_complete": True,
        "optional_future_work": [
            "validate on at least ten independent builds",
            "add independent spatial thermal fields from calibrated FEM or thermography",
            "recalibrate uncertainty intervals on an external build set",
            "evaluate real-time latency and control safety outside the present research scope",
        ],
    }
    (paths.output_dir / "Stage4_6_Final_Summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    report: list[str] = [
        "# Stage 4.6 — Final evidence synthesis and project lock",
        "",
        "## Why the results are separated into tasks",
        "",
        "Stage 3 predicts one scalar target: the next thermal-event peak. Stages 4.2–4.5 reconstruct or predict complete thermocouple traces. Their MAE values must not be ranked against each other as though they were the same target. The final decision is therefore made separately for each use case.",
        "",
        "## Locked model decisions",
        "",
    ]
    report.extend(
        _write_markdown_table(
            selection,
            ["use_case", "recommended_model", "reference_MAE_C", "decision"],
        )
    )
    report.extend(
        [
            "",
            "## Next-event peak forecasting",
            "",
            f"The final primary model is **PhysicsResidualRidgeCausal**, with LOBO MAE {stage3['best_causal_mae_C']:.3f} °C. It remains the operationally defensible choice because it does not use the future dwell interval. The schedule-aware PhysicsMemory model reaches {stage3['best_overall_mae_C']:.3f} °C, but must be reported separately.",
            "",
            "## PINN conclusions",
            "",
            f"Within W2, the sensor-constrained PINN achieved held-out-event MAE {stage4_2['sensor_constrained_PINN_holdout_metrics']['mae_C']:.3f} °C versus {stage4_2['data_only_holdout_metrics']['mae_C']:.3f} °C for the matched data-only network. This supports a modest within-build physics regularization effect, not a validated spatial field.",
            "",
            "Strict cross-build testing showed that an unconstrained conditional PINN and a few-shot PINN adapter were inferior to the causal baseline. Stage 4.5 therefore preserves the baseline and permits only a bounded residual correction when early-build evidence opens the gate.",
            "",
            "## Stage 4.5 paired evidence",
            "",
            f"At the primary five-event budget, the pooled event-balanced MAE changed from {stage4_5['primary_pooled_event_balanced_MAE_C']['CausalBaseline']:.3f} °C to {stage4_5['primary_pooled_event_balanced_MAE_C']['UncertaintyGatedHybrid']:.3f} °C, a {stage4_5['primary_hybrid_change_vs_causal_baseline_percent']:.2f}% reduction.",
            f"Across {paired_summary['pooled']['n_future_events']} future events, the mean paired event-MAE improvement was {paired_summary['pooled']['mean_event_MAE_improvement_C']:.3f} °C. The hierarchical build/event bootstrap 95% interval was [{bootstrap_ci[0]:.3f}, {bootstrap_ci[1]:.3f}] °C. Because this interval includes zero, superiority over the fallback is **not statistically conclusive at the independent-build level**.",
            "",
            "## Uncertainty audit",
            "",
            f"The nominal 90% intervals achieved {100.0 * uncertainty_pooled['event_balanced_coverage']:.1f}% event-balanced empirical coverage, but their mean width was {uncertainty_pooled['mean_interval_width_C']:.1f} °C. The intervals are therefore conservative but insufficiently sharp for control or deployment.",
            "",
        ]
    )
    report.extend(
        _write_markdown_table(
            uncertainty_by_build,
            [
                "heldout_build",
                "event_balanced_coverage",
                "mean_interval_width_C",
                "event_balanced_MAE_C",
                "width_to_twice_MAE_ratio",
            ],
        )
    )
    report.extend(
        [
            "",
            "## Final claim boundary",
            "",
            "Supported claim: an audited proof-of-concept for causal next-event peak forecasting, within-build sensor-constrained PINN reconstruction, and a safety-gated early-build hybrid.",
            "",
            "Unsupported claims: industrial readiness, sensor-free operation, validated 2D/3D field accuracy, broad process generalization, or guaranteed hybrid improvement on each future event.",
            "",
            "## Final conclusion",
            "",
            summary["locked_conclusion"],
            "",
            "Stage 4.6 closes the planned research pipeline. Additional work is optional expansion rather than a required continuation of the current project.",
        ]
    )
    (paths.output_dir / "Stage4_6_Final_Report.md").write_text("\n".join(report), encoding="utf-8")

    manuscript: list[str] = [
        "# Manuscript-ready results summary",
        "",
        "## Primary forecasting result",
        "",
        f"Under leave-one-build-out validation across 71 next-event transitions, the strictly causal physics-residual Ridge model achieved MAE {stage3['best_causal_mae_C']:.2f} °C. The schedule-aware thermal-memory model achieved MAE {stage3['best_overall_mae_C']:.2f} °C and is reported separately because it requires the next deposition interval.",
        "",
        "## PINN result",
        "",
        f"For within-build W2 reconstruction, physics-informed training reduced held-out-event MAE from {stage4_2['data_only_holdout_metrics']['mae_C']:.2f} to {stage4_2['sensor_constrained_PINN_holdout_metrics']['mae_C']:.2f} °C. Strict leave-one-build-out transfer failed, motivating a causal-fallback hybrid.",
        "",
        "## Safety-gated hybrid",
        "",
        f"After five early events, the gated hybrid reduced future event-balanced MAE from {stage4_5['primary_pooled_event_balanced_MAE_C']['CausalBaseline']:.2f} to {stage4_5['primary_pooled_event_balanced_MAE_C']['UncertaintyGatedHybrid']:.2f} °C. However, the hierarchical bootstrap 95% interval for paired improvement ({bootstrap_ci[0]:.2f} to {bootstrap_ci[1]:.2f} °C) crossed zero, and the 90% interval width remained {uncertainty_pooled['mean_interval_width_C']:.1f} °C. The hybrid should therefore be described as promising but not deployment-ready.",
    ]
    (paths.output_dir / "MANUSCRIPT_RESULTS.md").write_text("\n".join(manuscript), encoding="utf-8")

    model_card = [
        "# Final model card",
        "",
        "## Primary model",
        "PhysicsResidualRidgeCausal for next-event peak forecasting.",
        "",
        "## Intended use",
        "Research forecasting of the next WAAM thermal-event peak from recent thermocouple history in the studied process range.",
        "",
        "## Secondary research components",
        "The W2 sensor-constrained PINN is a within-build reconstruction model. The Stage 4.5 hybrid is a new-build future-trace proof-of-concept requiring five early events and a mandatory fallback gate.",
        "",
        "## Prohibited interpretation",
        "Do not describe any generated spatial contour as independently validated away from the four thermocouple coordinates. Do not describe the project as an autonomous controller or as validated beyond three independent builds.",
        "",
        "## Known risks",
        "Thermal extremes, W3 sensor-composition changes, small independent sample size, broad uncertainty intervals, and distribution shift between pass strategies.",
    ]
    (paths.output_dir / "FINAL_MODEL_CARD.md").write_text("\n".join(model_card), encoding="utf-8")

    return summary
