from __future__ import annotations

import numpy as np
import pandas as pd

CHANNELS = ("D1", "D2", "U1", "U2")


def _safe_gradient(y: np.ndarray, t: np.ndarray) -> np.ndarray:
    if len(y) < 3:
        return np.zeros_like(y)
    return np.gradient(y, t)


def extract_event_features(
    clean: pd.DataFrame,
    events: pd.DataFrame,
    sample_name: str,
    process: dict,
    channel_weights: dict[str, float] | None = None,
) -> pd.DataFrame:
    """Extract event-k features only; targets are attached from event k+1 later."""
    rows: list[dict] = []
    time = clean["time_s"].to_numpy(dtype=float)

    for event in events.itertuples(index=False):
        start, peak, end = int(event.start_index), int(event.peak_index), int(event.end_index)
        row: dict[str, float | int | str] = {
            "sample": sample_name,
            "physical_sample": str(process.get("physical_sample", sample_name)),
            "recording_segment_id": str(process.get("recording_segment_id", "A")),
            "sequence_id": f"{process.get('physical_sample', sample_name)}::{process.get('recording_segment_id', 'A')}",
            "recording_gap_before_unknown": int(bool(process.get("recording_gap_before_unknown", False))),
            "build_id": process["build_id"],
            "event_id": int(event.event_id),
            "global_event_id": int(getattr(event, "global_event_id", event.event_id)),
            "start_time_s": float(event.start_time_s),
            "peak_time_s": float(event.peak_time_s),
            "end_time_s": float(event.end_time_s),
            "event_duration_s": float(event.event_duration_s),
            "previous_peak_interval_s": float(event.previous_peak_interval_s),
            "current_A": float(process["current_A"]),
            "voltage_V": float(process["voltage_V"]),
            "wire_feed_rate_mm_s": float(process["wire_feed_rate_mm_s"]),
            "travel_speed_cm_min": float(process["travel_speed_cm_min"]),
            "travel_speed_mm_s": float(process["travel_speed_mm_s"]),
            "heat_input_kJ_mm": float(process["heat_input_kJ_mm"]),
            "gas_flow_rate_L_min": float(process["gas_flow_rate_L_min"]),
            "is_double_pass": int(process["weld_pass_type"] == "double-pass"),
            "passes_per_layer": int(process.get("passes_per_layer", 1)),
            "expected_layer_count_approx": int(process.get("expected_layer_count_approx", 0)),
        }
        t = time[start : end + 1]
        event_peaks: list[float] = []
        event_starts: list[float] = []
        event_ends: list[float] = []
        event_weights: list[float] = []
        for channel in CHANNELS:
            y = clean[channel].to_numpy(dtype=float)[start : end + 1]
            local_peak = int(np.argmax(y))
            gradient = _safe_gradient(y, t)
            post_peak_gradient = gradient[local_peak:]
            pre_peak_gradient = gradient[: local_peak + 1]
            peak_value = float(np.max(y))
            start_value = float(y[0])
            end_value = float(y[-1])
            weight = float((channel_weights or {}).get(channel, 1.0))
            event_peaks.append(peak_value)
            event_starts.append(start_value)
            event_ends.append(end_value)
            event_weights.append(weight)
            row.update(
                {
                    f"{channel}_start_C": start_value,
                    f"{channel}_end_C": end_value,
                    f"{channel}_peak_C": peak_value,
                    f"{channel}_mean_C": float(np.mean(y)),
                    f"{channel}_std_C": float(np.std(y)),
                    f"{channel}_time_to_peak_s": float(t[local_peak] - t[0]),
                    f"{channel}_max_heating_rate_C_s": float(np.max(pre_peak_gradient)),
                    f"{channel}_max_cooling_rate_C_s": float(np.min(post_peak_gradient)),
                    f"{channel}_thermal_exposure_C_s": float(
                        np.trapezoid(np.clip(y - y[0], 0.0, None), t)
                    ),
                }
            )
        weights_array = np.asarray(event_weights, dtype=float)
        if np.sum(weights_array) <= 0:
            weights_array = np.ones_like(weights_array)
        row["consensus_start_C"] = float(np.average(event_starts, weights=weights_array))
        row["consensus_end_C"] = float(np.average(event_ends, weights=weights_array))
        row["consensus_peak_C"] = float(np.average(event_peaks, weights=weights_array))
        rows.append(row)
    return pd.DataFrame(rows)


def build_next_layer_dataset(event_features: pd.DataFrame) -> pd.DataFrame:
    """Create a true forecasting table: event k predicts event k+1.

    No feature from the future event is included among X columns. Targets are
    shifted backward within each build, and the final event has no target.
    """
    frames: list[pd.DataFrame] = []
    grouping_column = "sequence_id" if "sequence_id" in event_features.columns else "sample"
    for _, group in event_features.groupby(grouping_column, sort=False):
        group = group.sort_values("event_id").copy()
        for channel in CHANNELS:
            group[f"target_next_{channel}_peak_C"] = group[f"{channel}_peak_C"].shift(-1)
        group["target_next_consensus_peak_C"] = group["consensus_peak_C"].shift(-1)
        group["forecast_horizon_s"] = group["peak_time_s"].shift(-1) - group["peak_time_s"]
        frames.append(group.iloc[:-1].copy())
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
