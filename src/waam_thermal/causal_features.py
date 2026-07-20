from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd

CHANNELS = ("D1", "D2", "U1", "U2")


def _safe_gradient(y: np.ndarray, t: np.ndarray) -> np.ndarray:
    if len(y) < 3 or np.allclose(t[-1], t[0]):
        return np.zeros_like(y, dtype=float)
    return np.gradient(y, t)


def _weighted(values: Iterable[float], weights: Iterable[float]) -> float:
    values_array = np.asarray(list(values), dtype=float)
    weights_array = np.asarray(list(weights), dtype=float)
    valid = np.isfinite(values_array) & np.isfinite(weights_array) & (weights_array > 0)
    if not np.any(valid):
        return float(np.nanmean(values_array))
    return float(np.average(values_array[valid], weights=weights_array[valid]))


def extract_causal_event_features(
    clean: pd.DataFrame,
    events: pd.DataFrame,
    qc: pd.DataFrame,
    sample_name: str,
    process: dict,
    baseline_window_s: float = 20.0,
) -> pd.DataFrame:
    """Build event features available no later than the current thermal peak.

    This deliberately avoids event end times, post-peak cooling, and valley-defined
    event boundaries because those can depend on the *next* deposition event. The
    resulting table is appropriate for forecasting the next observable deposition
    event after the current peak has occurred.
    """
    if events.empty:
        return pd.DataFrame()

    time = clean["time_s"].to_numpy(dtype=float)
    if len(time) < 2:
        raise ValueError("Cleaned thermocouple table is too short")
    dt = float(np.median(np.diff(time)))
    baseline_points = max(2, int(round(baseline_window_s / dt)))

    weight_map = {
        str(row.channel): float(row.model_weight)
        for row in qc.itertuples(index=False)
    }
    rows: list[dict[str, float | int | str]] = []

    for event in events.sort_values("event_id").itertuples(index=False):
        trigger = int(event.trigger_index)
        peak = int(event.peak_index)
        if peak < trigger:
            peak = trigger
        trigger = max(0, min(trigger, len(clean) - 1))
        peak = max(trigger, min(peak, len(clean) - 1))
        baseline_start = max(0, trigger - baseline_points)
        window_slice = slice(trigger, peak + 1)
        baseline_slice = slice(baseline_start, trigger + 1)
        t_window = time[window_slice]

        row: dict[str, float | int | str] = {
            "sample": sample_name,
            "physical_sample": str(process.get("physical_sample", sample_name)),
            "recording_segment_id": str(process.get("recording_segment_id", "A")),
            "sequence_id": f"{process.get('physical_sample', sample_name)}::{process.get('recording_segment_id', 'A')}",
            "recording_gap_before_unknown": int(bool(process.get("recording_gap_before_unknown", False))),
            "build_id": str(process["build_id"]),
            "event_id": int(event.event_id),
            "global_event_id": int(getattr(event, "global_event_id", event.event_id)),
            "prediction_time_s": float(time[peak]),
            "trigger_time_s": float(time[trigger]),
            "trigger_to_peak_s": float(time[peak] - time[trigger]),
            "previous_trigger_interval_s": float(
                getattr(event, "previous_trigger_interval_s", np.nan)
            ),
            "event_confidence": str(getattr(event, "event_confidence", "unknown")),
            "sensor_vote_count": int(getattr(event, "sensor_vote_count", 0)),
            "arc_power_W": float(process["current_A"] * process["voltage_V"]),
            "current_A": float(process["current_A"]),
            "voltage_V": float(process["voltage_V"]),
            "wire_feed_rate_mm_s": float(process["wire_feed_rate_mm_s"]),
            "travel_speed_mm_s": float(process["travel_speed_mm_s"]),
            "heat_input_kJ_mm": float(process["heat_input_kJ_mm"]),
            "gas_flow_rate_L_min": float(process["gas_flow_rate_L_min"]),
            "is_double_pass": int(process["weld_pass_type"] == "double-pass"),
            "passes_per_layer": int(process.get("passes_per_layer", 1)),
            "expected_layer_count_approx": int(process.get("expected_layer_count_approx", 0)),
        }

        baselines: list[float] = []
        peaks: list[float] = []
        rises: list[float] = []
        heating_rates: list[float] = []
        exposures: list[float] = []
        weights: list[float] = []

        for channel in CHANNELS:
            y_all = clean[channel].to_numpy(dtype=float)
            baseline = float(np.median(y_all[baseline_slice]))
            y = y_all[window_slice]
            local_peak = float(np.max(y))
            rise = float(local_peak - baseline)
            gradient = _safe_gradient(y, t_window)
            max_heating = float(np.max(gradient)) if len(gradient) else 0.0
            exposure = float(
                np.trapezoid(np.clip(y - baseline, 0.0, None), t_window)
                if len(y) > 1
                else 0.0
            )
            weight = float(weight_map.get(channel, 1.0))

            row.update(
                {
                    f"{channel}_baseline_C": baseline,
                    f"{channel}_peak_to_cutoff_C": local_peak,
                    f"{channel}_rise_to_cutoff_C": rise,
                    f"{channel}_max_heating_rate_to_cutoff_C_s": max_heating,
                    f"{channel}_prepeak_exposure_C_s": exposure,
                }
            )
            baselines.append(baseline)
            peaks.append(local_peak)
            rises.append(rise)
            heating_rates.append(max_heating)
            exposures.append(exposure)
            weights.append(weight)

        row["consensus_baseline_C"] = _weighted(baselines, weights)
        row["consensus_peak_C"] = _weighted(peaks, weights)
        row["consensus_rise_C"] = _weighted(rises, weights)
        row["sensor_peak_std_C"] = float(np.nanstd(peaks))
        row["sensor_rise_std_C"] = float(np.nanstd(rises))
        row["median_max_heating_rate_C_s"] = float(np.nanmedian(heating_rates))
        row["mean_prepeak_exposure_C_s"] = float(np.nanmean(exposures))
        rows.append(row)

    return pd.DataFrame(rows)


def build_causal_next_event_dataset(event_features: pd.DataFrame) -> pd.DataFrame:
    """Attach history-only features and the next-event consensus-peak target."""
    frames: list[pd.DataFrame] = []
    grouping_column = "sequence_id" if "sequence_id" in event_features.columns else "sample"
    for _, group in event_features.groupby(grouping_column, sort=False):
        group = group.sort_values("event_id").copy()
        current_peak = group["consensus_peak_C"]
        group["lag2_consensus_peak_C"] = current_peak.shift(1)
        group["lag1_peak_delta_C"] = current_peak - current_peak.shift(1)
        group["rolling2_peak_mean_C"] = current_peak.rolling(2, min_periods=1).mean()
        group["rolling3_peak_mean_C"] = current_peak.rolling(3, min_periods=1).mean()
        group["target_next_consensus_peak_C"] = current_peak.shift(-1)
        group["target_next_event_time_s"] = group["prediction_time_s"].shift(-1)
        group["forecast_horizon_s"] = (
            group["target_next_event_time_s"] - group["prediction_time_s"]
        )
        frames.append(group.iloc[:-1].copy())
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


PROCESS_FEATURES = [
    "global_event_id",
    "previous_trigger_interval_s",
    "arc_power_W",
    "heat_input_kJ_mm",
    "travel_speed_mm_s",
    "wire_feed_rate_mm_s",
    "is_double_pass",
]

CAUSAL_FEATURES = [
    *PROCESS_FEATURES,
    "trigger_to_peak_s",
    "consensus_baseline_C",
    "consensus_peak_C",
    "consensus_rise_C",
    "sensor_peak_std_C",
    "sensor_rise_std_C",
    "median_max_heating_rate_C_s",
    "mean_prepeak_exposure_C_s",
    "lag2_consensus_peak_C",
    "rolling2_peak_mean_C",
    "rolling3_peak_mean_C",
    "lag1_peak_delta_C",
]

TARGET_COLUMN = "target_next_consensus_peak_C"
