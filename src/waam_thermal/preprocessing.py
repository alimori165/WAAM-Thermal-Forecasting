from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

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


def longest_constant_run_seconds(values: np.ndarray, dt: float, tolerance: float = 1e-12) -> float:
    if len(values) == 0:
        return 0.0
    longest = current = 1
    for idx in range(1, len(values)):
        if abs(values[idx] - values[idx - 1]) <= tolerance:
            current += 1
            longest = max(longest, current)
        else:
            current = 1
    return float(longest * dt)


def frozen_tail_start(values: np.ndarray, dt: float, minimum_seconds: float) -> int | None:
    if len(values) < 2:
        return None
    idx = len(values) - 1
    while idx > 0 and values[idx] == values[idx - 1]:
        idx -= 1
    run_seconds = (len(values) - idx) * dt
    return idx + 1 if run_seconds >= minimum_seconds else None


def preprocess_aligned(
    aligned: pd.DataFrame,
    dt: float,
    settings: dict,
) -> tuple[pd.DataFrame, dict[str, dict[str, float]]]:
    """Clean and smooth four aligned channels without using future targets."""
    result = aligned[["time_s"]].copy()
    diagnostics: dict[str, dict[str, float]] = {}
    low, high = settings["valid_temperature_range_C"]
    spike_window = max(3, int(round(settings["spike_window_s"] / dt)))
    if spike_window % 2 == 0:
        spike_window += 1

    valid_end = len(aligned)
    for channel in CHANNELS:
        values = aligned[channel].to_numpy(dtype=float).copy()
        invalid = (~np.isfinite(values)) | (values < low) | (values > high)
        values[invalid] = np.nan
        values = pd.Series(values).interpolate(limit_direction="both").to_numpy(copy=True)

        tail_start = frozen_tail_start(
            values, dt, float(settings["frozen_tail_min_s"])
        )
        if tail_start is not None:
            valid_end = min(valid_end, tail_start)

        median = (
            pd.Series(values)
            .rolling(spike_window, center=True, min_periods=1)
            .median()
            .to_numpy(copy=True)
        )
        spike_mask = np.abs(values - median) > float(settings["spike_threshold_C"])
        values[spike_mask] = median[spike_mask]

        smooth_window = _odd_window(
            float(settings["smoothing_window_s"]), dt, len(values)
        )
        smoothed = savgol_filter(values, smooth_window, polyorder=min(3, smooth_window - 1))
        result[channel] = smoothed
        diagnostics[channel] = {
            "invalid_fraction": float(np.mean(invalid)),
            "spike_fraction": float(np.mean(spike_mask)),
            "frozen_tail_start_index": float(tail_start if tail_start is not None else -1),
            "frozen_tail_trimmed_s": float((len(values) - tail_start) * dt if tail_start is not None else 0.0),
        }

    result = result.iloc[:valid_end].reset_index(drop=True)
    for channel in CHANNELS:
        diagnostics[channel]["longest_constant_run_s"] = longest_constant_run_seconds(
            result[channel].to_numpy(dtype=float), dt
        )
    return result, diagnostics
