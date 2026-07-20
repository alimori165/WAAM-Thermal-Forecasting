from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.signal import find_peaks, savgol_filter

CHANNELS = ("D1", "D2", "U1", "U2")


def _odd_window(seconds: float, dt: float, n: int, minimum: int = 5) -> int:
    window = max(minimum, int(round(seconds / dt)))
    if window % 2 == 0:
        window += 1
    if window >= n:
        window = n - 1 if n % 2 == 0 else n
    if window % 2 == 0:
        window -= 1
    return max(3, window)


def build_aggregate_signal(
    clean: pd.DataFrame,
    qc: pd.DataFrame,
    dt: float,
    baseline_window_s: float,
    smoothing_s: float = 5.0,
) -> np.ndarray:
    """Build a quality-weighted normalized temperature-response signal."""
    n_baseline = max(5, int(round(baseline_window_s / dt)))
    normalized: list[np.ndarray] = []
    weights: list[float] = []
    fallback: list[tuple[np.ndarray, float]] = []

    for channel in CHANNELS:
        row = qc.loc[qc["channel"] == channel].iloc[0]
        weight = float(row["model_weight"])
        if weight <= 0:
            continue
        y = clean[channel].to_numpy(dtype=float)
        baseline = float(np.median(y[:n_baseline]))
        scale = max(float(np.percentile(y, 99) - baseline), 5.0)
        signal = np.clip((y - baseline) / scale, -0.5, 2.0)
        fallback.append((signal, weight))
        if weight >= 0.50:
            normalized.append(signal)
            weights.append(weight)

    if normalized:
        aggregate = np.average(np.vstack(normalized), axis=0, weights=np.asarray(weights))
    elif fallback:
        matrix = np.vstack([item[0] for item in fallback])
        fallback_weights = np.asarray([item[1] for item in fallback], dtype=float)
        aggregate = np.average(matrix, axis=0, weights=fallback_weights)
    else:
        raise ValueError("No usable thermocouple channels remain after QC")

    window = _odd_window(smoothing_s, dt, len(aggregate))
    return savgol_filter(aggregate, window, polyorder=min(3, window - 1))


def build_derivative_consensus_signal(
    clean: pd.DataFrame,
    qc: pd.DataFrame,
    dt: float,
    settings: dict,
) -> tuple[np.ndarray, pd.DataFrame]:
    """Build a multi-sensor heating-onset signal from positive dT/dt.

    Each usable channel is differentiated, smoothed, and normalized by its own
    high-percentile positive derivative. This prevents one high-amplitude sensor
    from dominating the event detector. Warning channels with model weight below
    ``minimum_channel_weight`` do not participate in the primary consensus.
    """
    minimum_weight = float(settings.get("minimum_channel_weight", 0.50))
    derivative_smoothing_s = float(settings.get("derivative_smoothing_s", 3.0))
    aggregate_smoothing_s = float(settings.get("derivative_aggregate_smoothing_s", 1.0))
    scale_percentile = float(settings.get("derivative_scale_percentile", 99.5))
    clip_max = float(settings.get("derivative_normalized_clip", 3.0))

    time = clean["time_s"].to_numpy(dtype=float)
    normalized = pd.DataFrame({"time_s": time})
    signals: list[np.ndarray] = []
    weights: list[float] = []

    for channel in CHANNELS:
        row = qc.loc[qc["channel"] == channel].iloc[0]
        weight = float(row["model_weight"])
        y = clean[channel].to_numpy(dtype=float)
        derivative = np.gradient(y, time)
        window = _odd_window(derivative_smoothing_s, dt, len(derivative))
        derivative = savgol_filter(derivative, window, polyorder=min(2, window - 1))
        scale = max(float(np.percentile(derivative, scale_percentile)), 0.10)
        derivative_normalized = np.clip(derivative / scale, 0.0, clip_max)
        normalized[channel] = derivative_normalized
        if weight >= minimum_weight:
            signals.append(derivative_normalized)
            weights.append(weight)

    if not signals:
        raise ValueError("No sensor channels satisfy the derivative-consensus QC threshold")

    consensus = np.average(np.vstack(signals), axis=0, weights=np.asarray(weights))
    window = _odd_window(aggregate_smoothing_s, dt, len(consensus))
    consensus = savgol_filter(consensus, window, polyorder=min(2, window - 1))
    normalized["derivative_consensus"] = consensus
    return consensus, normalized


def detect_deposition_events(
    clean: pd.DataFrame,
    temperature_aggregate: np.ndarray,
    derivative_consensus: np.ndarray,
    normalized_derivatives: pd.DataFrame,
    qc: pd.DataFrame,
    dt: float,
    settings: dict,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Detect heat-source activations using dT/dt and cross-sensor consensus.

    A candidate is retained only when:
      * at least the configured number of usable sensors vote for it;
      * votes include both D and U sensor sides when requested;
      * the median forward temperature rise across usable sensors is large enough;
      * the trigger is not within the recording-end guard interval.

    The derivative peak is the event trigger. The event thermal peak is then
    located in the normalized temperature aggregate during a forward window.
    """
    time = clean["time_s"].to_numpy(dtype=float)
    minimum_weight = float(settings.get("minimum_channel_weight", 0.50))
    usable_channels = [
        channel
        for channel in CHANNELS
        if float(qc.loc[qc["channel"] == channel, "model_weight"].iloc[0])
        >= minimum_weight
    ]

    min_distance = max(
        1, int(round(float(settings.get("minimum_event_separation_s", 60.0)) / dt))
    )
    candidates, properties = find_peaks(
        derivative_consensus,
        distance=min_distance,
        height=float(settings.get("minimum_derivative_height_normalized", 0.10)),
        prominence=float(settings.get("minimum_derivative_prominence_normalized", 0.05)),
    )
    if len(candidates) == 0:
        return pd.DataFrame(), candidates, np.array([], dtype=int)

    vote_radius = max(1, int(round(float(settings.get("sensor_vote_window_s", 15.0)) / dt)))
    vote_threshold = float(settings.get("channel_vote_threshold_normalized", 0.14))
    minimum_votes = int(settings.get("minimum_channel_votes", 2))
    require_both_sides = bool(settings.get("require_both_sensor_sides", True))
    before_points = max(
        1, int(round(float(settings.get("temperature_rise_window_before_s", 20.0)) / dt))
    )
    after_points = max(
        1, int(round(float(settings.get("temperature_rise_window_after_s", 60.0)) / dt))
    )
    minimum_rise_C = float(settings.get("minimum_median_channel_rise_C", 20.0))
    minimum_partial_vote_rise_C = float(
        settings.get("minimum_partial_vote_median_rise_C", 30.0)
    )
    end_guard_s = float(settings.get("recording_end_guard_s", 20.0))
    peak_search_points = max(
        1, int(round(float(settings.get("temperature_peak_search_after_trigger_s", 60.0)) / dt))
    )

    accepted: list[dict] = []
    for candidate_idx, trigger in enumerate(candidates):
        if float(time[-1] - time[trigger]) < end_guard_s:
            continue

        local = slice(
            max(0, trigger - vote_radius),
            min(len(time), trigger + vote_radius + 1),
        )
        votes: list[str] = []
        vote_strengths: dict[str, float] = {}
        for channel in usable_channels:
            strength = float(normalized_derivatives[channel].iloc[local].max())
            vote_strengths[channel] = strength
            if strength >= vote_threshold:
                votes.append(channel)

        sides = sorted({channel[0] for channel in votes})
        if len(votes) < minimum_votes:
            continue
        if require_both_sides and len(sides) < 2:
            continue

        pre_start = max(0, trigger - before_points)
        post_end = min(len(time), trigger + after_points + 1)
        channel_rises: dict[str, float] = {}
        for channel in usable_channels:
            y = clean[channel].to_numpy(dtype=float)
            baseline = float(np.median(y[pre_start : trigger + 1]))
            channel_rises[channel] = float(np.max(y[trigger:post_end]) - baseline)
        median_rise = float(np.median(list(channel_rises.values())))
        if median_rise < minimum_rise_C:
            continue
        # A partial sensor consensus is accepted only when the thermal rise is
        # stronger. This rejects small synchronized logger/sensor glitches while
        # retaining real events that are weak or delayed at one sensor.
        if len(votes) < len(usable_channels) and median_rise < minimum_partial_vote_rise_C:
            continue

        search_end = min(len(time), trigger + peak_search_points + 1)
        thermal_peak = trigger + int(
            np.argmax(temperature_aggregate[trigger:search_end])
        )
        vote_fraction = len(votes) / max(len(usable_channels), 1)
        confidence = "high" if vote_fraction >= 0.75 and median_rise >= 30.0 else "medium"

        accepted.append(
            {
                "trigger_index": int(trigger),
                "thermal_peak_index": int(thermal_peak),
                "trigger_time_s": float(time[trigger]),
                "thermal_peak_time_s": float(time[thermal_peak]),
                "derivative_peak": float(derivative_consensus[trigger]),
                "derivative_prominence": float(properties["prominences"][candidate_idx]),
                "sensor_vote_count": int(len(votes)),
                "sensor_votes": ";".join(votes),
                "sensor_side_count": int(len(sides)),
                "sensor_sides": ";".join(sides),
                "median_channel_rise_C": median_rise,
                "event_confidence": confidence,
                **{f"{channel}_rise_C": channel_rises.get(channel, np.nan) for channel in CHANNELS},
                **{f"{channel}_vote_strength": vote_strengths.get(channel, np.nan) for channel in CHANNELS},
            }
        )

    if not accepted:
        return pd.DataFrame(), np.array([], dtype=int), np.array([], dtype=int)

    # Boundaries are valleys in the temperature aggregate between accepted peaks.
    accepted_peak_indices = np.asarray(
        [row["thermal_peak_index"] for row in accepted], dtype=int
    )
    valleys: list[int] = []
    for left, right in zip(accepted_peak_indices[:-1], accepted_peak_indices[1:]):
        segment = temperature_aggregate[left : right + 1]
        valleys.append(left + int(np.argmin(segment)))
    boundaries = np.asarray([0, *valleys, len(time) - 1], dtype=int)

    rows: list[dict] = []
    for idx, event in enumerate(accepted):
        start = int(boundaries[idx])
        end = int(boundaries[idx + 1])
        peak = int(event["thermal_peak_index"])
        trigger = int(event["trigger_index"])
        row = {
            "event_id": idx + 1,
            "start_index": start,
            "trigger_index": trigger,
            "peak_index": peak,
            "end_index": end,
            "start_time_s": float(time[start]),
            "trigger_time_s": float(time[trigger]),
            "peak_time_s": float(time[peak]),
            "end_time_s": float(time[end]),
            "event_duration_s": float(time[end] - time[start]),
            "aggregate_peak": float(temperature_aggregate[peak]),
            "previous_trigger_interval_s": (
                float(time[trigger] - time[int(accepted[idx - 1]["trigger_index"])])
                if idx > 0
                else np.nan
            ),
            "previous_peak_interval_s": (
                float(time[peak] - time[int(accepted[idx - 1]["thermal_peak_index"])])
                if idx > 0
                else np.nan
            ),
            **{
                key: value
                for key, value in event.items()
                if key not in {"trigger_index", "thermal_peak_index", "trigger_time_s", "thermal_peak_time_s"}
            },
        }
        rows.append(row)

    return pd.DataFrame(rows), np.asarray([row["trigger_index"] for row in accepted]), boundaries


# Backward-compatible alias for any external code importing the old name.
def detect_layer_events(*args, **kwargs):
    return detect_deposition_events(*args, **kwargs)


def build_audited_events_from_trigger_times(
    clean: pd.DataFrame,
    temperature_aggregate: np.ndarray,
    derivative_consensus: np.ndarray,
    normalized_derivatives: pd.DataFrame,
    qc: pd.DataFrame,
    dt: float,
    settings: dict,
    trigger_times_s: list[float],
) -> pd.DataFrame:
    """Build event records from a reviewed trigger-time list.

    This is used only for a recording with documented sensor reconnection and
    detector instability. Trigger times must come from cross-sensor/visual review;
    thermal peaks, channel rises, votes, and valley boundaries are recomputed from
    the cleaned recording so downstream features remain reproducible.
    """
    time = clean["time_s"].to_numpy(dtype=float)
    minimum_weight = float(settings.get("minimum_channel_weight", 0.50))
    usable_channels = [
        channel for channel in CHANNELS
        if float(qc.loc[qc["channel"] == channel, "model_weight"].iloc[0]) >= minimum_weight
    ]
    vote_radius = max(1, int(round(float(settings.get("sensor_vote_window_s", 15.0)) / dt)))
    vote_threshold = float(settings.get("channel_vote_threshold_normalized", 0.14))
    before_points = max(1, int(round(float(settings.get("temperature_rise_window_before_s", 20.0)) / dt)))
    after_points = max(1, int(round(float(settings.get("temperature_rise_window_after_s", 60.0)) / dt)))
    peak_search_points = max(1, int(round(float(settings.get("temperature_peak_search_after_trigger_s", 60.0)) / dt)))

    accepted: list[dict] = []
    for requested_time in sorted(float(value) for value in trigger_times_s):
        trigger = int(np.argmin(np.abs(time - requested_time)))
        search_end = min(len(time), trigger + peak_search_points + 1)
        thermal_peak = trigger + int(np.argmax(temperature_aggregate[trigger:search_end]))
        local = slice(max(0, trigger - vote_radius), min(len(time), trigger + vote_radius + 1))
        votes: list[str] = []
        vote_strengths: dict[str, float] = {}
        for channel in usable_channels:
            strength = float(normalized_derivatives[channel].iloc[local].max())
            vote_strengths[channel] = strength
            if strength >= vote_threshold:
                votes.append(channel)
        sides = sorted({channel[0] for channel in votes})

        pre_start = max(0, trigger - before_points)
        post_end = min(len(time), trigger + after_points + 1)
        channel_rises: dict[str, float] = {}
        for channel in usable_channels:
            y = clean[channel].to_numpy(dtype=float)
            baseline = float(np.median(y[pre_start:trigger + 1]))
            channel_rises[channel] = float(np.max(y[trigger:post_end]) - baseline)
        median_rise = float(np.median(list(channel_rises.values()))) if channel_rises else float("nan")
        accepted.append(
            {
                "trigger_index": trigger,
                "thermal_peak_index": thermal_peak,
                "trigger_time_s": float(time[trigger]),
                "thermal_peak_time_s": float(time[thermal_peak]),
                "derivative_peak": float(derivative_consensus[trigger]),
                "derivative_prominence": float("nan"),
                "sensor_vote_count": len(votes),
                "sensor_votes": ";".join(votes),
                "sensor_side_count": len(sides),
                "sensor_sides": ";".join(sides),
                "median_channel_rise_C": median_rise,
                "event_confidence": "audited",
                "event_detection_source": "reviewed_trigger_list",
                **{f"{channel}_rise_C": channel_rises.get(channel, np.nan) for channel in CHANNELS},
                **{f"{channel}_vote_strength": vote_strengths.get(channel, np.nan) for channel in CHANNELS},
            }
        )

    if not accepted:
        return pd.DataFrame()
    peak_indices = np.asarray([row["thermal_peak_index"] for row in accepted], dtype=int)
    valleys: list[int] = []
    for left, right in zip(peak_indices[:-1], peak_indices[1:]):
        segment = temperature_aggregate[left:right + 1]
        valleys.append(left + int(np.argmin(segment)))
    boundaries = np.asarray([0, *valleys, len(time) - 1], dtype=int)

    rows: list[dict] = []
    for idx, event in enumerate(accepted):
        start = int(boundaries[idx])
        end = int(boundaries[idx + 1])
        peak = int(event["thermal_peak_index"])
        trigger = int(event["trigger_index"])
        rows.append(
            {
                "event_id": idx + 1,
                "start_index": start,
                "trigger_index": trigger,
                "peak_index": peak,
                "end_index": end,
                "start_time_s": float(time[start]),
                "trigger_time_s": float(time[trigger]),
                "peak_time_s": float(time[peak]),
                "end_time_s": float(time[end]),
                "event_duration_s": float(time[end] - time[start]),
                "aggregate_peak": float(temperature_aggregate[peak]),
                "previous_trigger_interval_s": float(time[trigger] - time[int(accepted[idx - 1]["trigger_index"])]) if idx > 0 else np.nan,
                "previous_peak_interval_s": float(time[peak] - time[int(accepted[idx - 1]["thermal_peak_index"])]) if idx > 0 else np.nan,
                **{key: value for key, value in event.items() if key not in {"trigger_index", "thermal_peak_index", "trigger_time_s", "thermal_peak_time_s"}},
            }
        )
    return pd.DataFrame(rows)
