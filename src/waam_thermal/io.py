from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

CHANNEL_COLUMNS = {
    "D1": ("Time", "D1"),
    "D2": ("Time.1", "D2"),
    "U1": ("Time.2", "U1"),
    "U2": ("Time.3", "U2"),
}


def read_logger_csv(path: str | Path) -> pd.DataFrame:
    """Read the four thermocouple channels into tidy long format.

    Returns columns: time_s, channel, temperature_C.
    Duplicate timestamps are averaged rather than silently retained.
    """
    raw = pd.read_csv(path, low_memory=False)
    frames: list[pd.DataFrame] = []

    for channel, (time_col, temp_col) in CHANNEL_COLUMNS.items():
        if time_col not in raw.columns or temp_col not in raw.columns:
            raise ValueError(f"Missing columns for {channel}: {time_col}, {temp_col}")
        frame = pd.DataFrame(
            {
                "time_s": pd.to_numeric(raw[time_col], errors="coerce"),
                "temperature_C": pd.to_numeric(raw[temp_col], errors="coerce"),
            }
        ).dropna()
        frame = (
            frame.groupby("time_s", as_index=False)["temperature_C"]
            .mean()
            .sort_values("time_s")
        )
        frame["channel"] = channel
        frames.append(frame)

    return pd.concat(frames, ignore_index=True)[
        ["time_s", "channel", "temperature_C"]
    ]


def align_channels(long_df: pd.DataFrame) -> tuple[pd.DataFrame, float]:
    """Interpolate all channels to a common time grid over shared coverage."""
    channel_data: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    positive_steps: list[float] = []

    for channel, group in long_df.groupby("channel", sort=False):
        t = group["time_s"].to_numpy(dtype=float)
        y = group["temperature_C"].to_numpy(dtype=float)
        if len(t) < 3:
            raise ValueError(f"Channel {channel} contains fewer than three samples")
        steps = np.diff(t)
        positive_steps.extend(steps[steps > 0].tolist())
        channel_data[channel] = (t, y)

    if not positive_steps:
        raise ValueError("No positive time increments found")

    dt = float(np.median(positive_steps))
    start = max(t[0] for t, _ in channel_data.values())
    end = min(t[-1] for t, _ in channel_data.values())
    if end <= start:
        raise ValueError("Thermocouple channels do not share a common time range")

    grid = np.arange(start, end + 0.5 * dt, dt)
    aligned = pd.DataFrame({"time_s": grid})
    for channel, (t, y) in channel_data.items():
        aligned[channel] = np.interp(grid, t, y)
    return aligned, dt
