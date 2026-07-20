from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from waam_thermal.config import load_config
from waam_thermal.events import (
    build_aggregate_signal,
    build_derivative_consensus_signal,
    detect_deposition_events,
    build_audited_events_from_trigger_times,
)
from waam_thermal.features import build_next_layer_dataset, extract_event_features
from waam_thermal.io import align_channels, read_logger_csv
from waam_thermal.preprocessing import preprocess_aligned
from waam_thermal.sensor_qc import (
    build_declared_sensor_mapping,
    build_sensor_qc,
    infer_near_far_mapping,
)

CHANNELS = ("D1", "D2", "U1", "U2")


def crop_aligned(aligned: pd.DataFrame, window: list[float] | None) -> pd.DataFrame:
    if not window:
        return aligned.reset_index(drop=True)
    start, end = map(float, window)
    cropped = aligned.loc[(aligned["time_s"] >= start) & (aligned["time_s"] <= end)].copy()
    if len(cropped) < 10:
        raise ValueError(f"Configured valid window {window} leaves fewer than 10 rows")
    return cropped.reset_index(drop=True)


def save_plot(clean, temperature_aggregate, derivative_consensus, events, output_path, sample):
    fig, axes = plt.subplots(3, 1, figsize=(14, 11), sharex=True)
    for channel in CHANNELS:
        axes[0].plot(clean["time_s"], clean[channel], label=channel, linewidth=1.0)
    axes[0].set_ylabel("Temperature (°C)")
    axes[0].set_title(f"{sample}: audited thermocouple QC and thermal-layer events")
    axes[0].legend(ncol=4)
    axes[0].grid(True, alpha=0.25)

    axes[1].plot(clean["time_s"], temperature_aggregate, label="quality-weighted temperature")
    if not events.empty:
        axes[1].scatter(events["peak_time_s"], events["aggregate_peak"], marker="o", label="accepted events")
    axes[1].set_ylabel("Normalized temperature")
    axes[1].grid(True, alpha=0.25)
    axes[1].legend()

    axes[2].plot(clean["time_s"], derivative_consensus, label="positive dT/dt consensus")
    if not events.empty:
        axes[2].scatter(events["trigger_time_s"], events["derivative_peak"], marker="o", label="accepted onsets")
    axes[2].set_xlabel("Logger time (s)")
    axes[2].set_ylabel("Normalized heating rate")
    axes[2].grid(True, alpha=0.25)
    axes[2].legend()

    fig.tight_layout()
    fig.savefig(output_path, dpi=220)
    plt.close(fig)


def write_report(summary: dict[str, dict], config: dict, output_path: Path) -> None:
    lines = [
        "# Final Stage 1: Audited Data and Event Extraction",
        "",
        "Only the three successful builds are included in the main dataset. The failed first",
        "220 A attempt and the two rejected logger files remain archived under `data/auxiliary`.",
        "Logger restarts are separate forecasting sequences, so no target crosses a sensor",
        "reconnection boundary.",
        "",
        "## Working experimental mapping",
        "",
        "- W1: 140 A, double-pass, approximately 27 layers.",
        "- W2: 180 A, single-pass, approximately 26 layers.",
        "- W3: 220 A successful repeat, single-pass, approximately 24–25 layers.",
        "- D1/U1: near sensors at 20 mm; D2/U2: far sensors at 40 mm; all at 10 mm depth.",
        "",
        "## Accepted records",
        "",
        "| Recording | Build | Segment | Observed events | Approx. expected layers | Valid logger window | Included channels |",
        "|---|---|---|---:|---:|---|---|",
    ]
    for sample, item in summary.items():
        included = ", ".join(item["included_channels"])
        lines.append(
            f"| {sample} | {item['build_id']} | {item['recording_segment_id']} | "
            f"{item['detected_events']} | {item['expected_layer_count_approx']} | "
            f"{item['valid_time_window_s']} | {included} |"
        )
    totals = {}
    for item in summary.values():
        totals[item["build_id"]] = totals.get(item["build_id"], 0) + item["detected_events"]
    lines.extend(["", "## Observed event totals", ""])
    for build, count in sorted(totals.items()):
        lines.append(f"- **{build}: {count} accepted thermal-layer cycles**")
    lines.extend(
        [
            "",
            "## Conservative decisions",
            "",
            "- W3 segment S1 is truncated at 4670 s, before the U1 electrical failure.",
            "- U2 is excluded from W3 segment S0 because its initial baseline is invalid.",
            "- W1 and W3 logger restarts are sequence boundaries; no forecast crosses them.",
            "- Expected layer counts are approximate metadata and are not used to force detections.",
            "- The D1/U1 near and D2/U2 far mapping is a justified working assumption, not a surviving written sensor log.",
            "",
        ]
    )
    output_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=ROOT / "configs" / "experiment.json")
    parser.add_argument("--raw-dir", default=ROOT / "data" / "raw")
    parser.add_argument("--output-dir", default=ROOT / "results" / "stage1_final")
    args = parser.parse_args()

    config = load_config(args.config)
    raw_dir = Path(args.raw_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    declared_mapping_template = build_declared_sensor_mapping(config["experiment"]["sensor_mapping"])
    all_qc, all_declared_mapping, all_inferred_mapping, all_events, all_features = [], [], [], [], []
    summary: dict[str, dict] = {}

    for sample, process in config["samples"].items():
        if not bool(process.get("include_in_main_training", True)):
            continue
        csv_path = raw_dir / str(process.get("source_file", f"{sample}.csv"))
        if not csv_path.exists():
            raise FileNotFoundError(csv_path)

        long_df = read_logger_csv(csv_path)
        aligned, dt = align_channels(long_df)
        aligned = crop_aligned(aligned, process.get("valid_time_window_s"))
        clean, diagnostics = preprocess_aligned(aligned, dt, config["preprocessing"])
        qc = build_sensor_qc(
            clean,
            dt,
            diagnostics,
            config["preprocessing"]["baseline_window_s"],
            channel_weight_overrides=process.get("channel_weight_overrides"),
            channel_override_notes=process.get("channel_override_notes"),
        )
        declared_mapping = declared_mapping_template.copy()
        inferred_mapping = infer_near_far_mapping(qc)

        event_settings = dict(config["event_detection"])
        event_settings.update(process.get("event_detection_override", {}))
        temperature_aggregate = build_aggregate_signal(
            clean, qc, dt, config["preprocessing"]["baseline_window_s"], event_settings.get("aggregate_smoothing_s", 5.0)
        )
        derivative_consensus, normalized_derivatives = build_derivative_consensus_signal(clean, qc, dt, event_settings)
        if process.get("audited_trigger_times_s"):
            events = build_audited_events_from_trigger_times(
                clean, temperature_aggregate, derivative_consensus, normalized_derivatives,
                qc, dt, event_settings, list(process["audited_trigger_times_s"])
            )
        else:
            events, _, _ = detect_deposition_events(
                clean, temperature_aggregate, derivative_consensus, normalized_derivatives, qc, dt, event_settings
            )

        if not events.empty:
            offset = int(process.get("event_index_offset", 0))
            events["global_event_id"] = events["event_id"] + offset
            events["event_unit"] = str(process.get("event_unit", "thermal_layer_cycle"))
            events["passes_per_layer"] = int(process.get("passes_per_layer", 1))
            events["expected_layer_count_approx"] = int(process.get("expected_layer_count_approx", 0))

        channel_weights = dict(zip(qc["channel"], qc["model_weight"]))
        features = extract_event_features(clean, events, sample, process, channel_weights=channel_weights)

        physical_sample = str(process.get("physical_sample", sample))
        segment_id = str(process.get("recording_segment_id", "S0"))
        sequence_id = str(process.get("sequence_id", f"{physical_sample}::{segment_id}"))
        common_meta = {
            "sample": sample,
            "physical_sample": physical_sample,
            "recording_segment_id": segment_id,
            "sequence_id": sequence_id,
            "recording_gap_before_unknown": int(bool(process.get("recording_gap_before_unknown", False))),
            "sequence_break_before": int(bool(process.get("sequence_break_before", False))),
            "estimated_gap_before_s": float(process.get("estimated_gap_before_s", 0.0)),
            "build_id": process["build_id"],
        }
        for frame in (qc, declared_mapping, inferred_mapping):
            for col, value in reversed(list(common_meta.items())):
                frame.insert(0, col, value)
        if not events.empty:
            for col, value in reversed(list(common_meta.items())):
                events.insert(0, col, value)

        clean.to_csv(output_dir / f"{sample}_cleaned_channels.csv", index=False)
        pd.DataFrame({"time_s": clean["time_s"], "temperature_aggregate": temperature_aggregate}).to_csv(
            output_dir / f"{sample}_temperature_aggregate.csv", index=False
        )
        normalized_derivatives.to_csv(output_dir / f"{sample}_derivative_consensus.csv", index=False)
        save_plot(clean, temperature_aggregate, derivative_consensus, events, output_dir / f"{sample}_qc.png", sample)

        all_qc.append(qc)
        all_declared_mapping.append(declared_mapping)
        all_inferred_mapping.append(inferred_mapping)
        if not events.empty:
            all_events.append(events)
        if not features.empty:
            all_features.append(features)

        included_channels = qc.loc[qc["model_weight"] >= event_settings.get("minimum_channel_weight", 0.5), "channel"].tolist()
        summary[sample] = {
            "build_id": process["build_id"],
            "physical_sample": physical_sample,
            "recording_segment_id": segment_id,
            "sequence_id": sequence_id,
            "common_dt_s": float(dt),
            "duration_s": float(clean["time_s"].iloc[-1] - clean["time_s"].iloc[0]),
            "valid_time_window_s": process.get("valid_time_window_s"),
            "detected_events": int(len(events)),
            "expected_layer_count_approx": int(process.get("expected_layer_count_approx", 0)),
            "included_channels": included_channels,
            "source_file": str(process.get("source_file")),
        }

    qc_all = pd.concat(all_qc, ignore_index=True)
    declared_all = pd.concat(all_declared_mapping, ignore_index=True)
    inferred_all = pd.concat(all_inferred_mapping, ignore_index=True)
    events_all = pd.concat(all_events, ignore_index=True) if all_events else pd.DataFrame()
    features_all = pd.concat(all_features, ignore_index=True) if all_features else pd.DataFrame()
    forecast = build_next_layer_dataset(features_all) if not features_all.empty else pd.DataFrame()

    qc_all.to_csv(output_dir / "Sensor_QC.csv", index=False)
    declared_all.to_csv(output_dir / "Sensor_Mapping_Declared.csv", index=False)
    inferred_all.to_csv(output_dir / "Sensor_Mapping_Data_Only_Check.csv", index=False)
    events_all.to_csv(output_dir / "Accepted_Thermal_Layer_Events.csv", index=False)
    events_all.to_csv(output_dir / "Candidate_Deposition_Events.csv", index=False)
    features_all.to_csv(output_dir / "Event_Features.csv", index=False)
    forecast.to_csv(output_dir / "Next_Event_Forecasting_Dataset.csv", index=False)
    with (output_dir / "Stage1_Final_Summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    write_report(summary, config, output_dir / "Stage1_Final_Data_Audit_Report.md")

    print(json.dumps(summary, indent=2))
    print(f"\nSaved final Stage 1 outputs to: {output_dir}")


if __name__ == "__main__":
    main()
