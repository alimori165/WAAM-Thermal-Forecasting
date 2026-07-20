import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from waam_thermal.events import (
    build_aggregate_signal,
    build_derivative_consensus_signal,
    detect_deposition_events,
)


def test_consensus_requires_real_multichannel_heating_event():
    dt = 0.2
    time = np.arange(0.0, 300.0, dt)
    base = np.full_like(time, 30.0)
    clean = pd.DataFrame({"time_s": time})
    for channel, delay in zip(("D1", "D2", "U1", "U2"), (0.0, 1.0, 2.0, 3.0)):
        y = base.copy()
        event = time >= (100.0 + delay)
        y[event] += 100.0 * np.exp(-(time[event] - (100.0 + delay)) / 40.0)
        clean[channel] = y

    qc = pd.DataFrame(
        {
            "channel": ["D1", "D2", "U1", "U2"],
            "model_weight": [1.0, 1.0, 1.0, 1.0],
        }
    )
    settings = {
        "minimum_channel_weight": 0.5,
        "derivative_smoothing_s": 3.0,
        "derivative_aggregate_smoothing_s": 1.0,
        "derivative_scale_percentile": 99.5,
        "derivative_normalized_clip": 3.0,
        "minimum_event_separation_s": 60.0,
        "minimum_derivative_height_normalized": 0.10,
        "minimum_derivative_prominence_normalized": 0.05,
        "sensor_vote_window_s": 15.0,
        "channel_vote_threshold_normalized": 0.14,
        "minimum_channel_votes": 2,
        "require_both_sensor_sides": True,
        "temperature_rise_window_before_s": 20.0,
        "temperature_rise_window_after_s": 60.0,
        "minimum_median_channel_rise_C": 20.0,
        "temperature_peak_search_after_trigger_s": 60.0,
        "recording_end_guard_s": 20.0,
    }
    aggregate = build_aggregate_signal(clean, qc, dt, baseline_window_s=20.0)
    derivative, normalized = build_derivative_consensus_signal(clean, qc, dt, settings)
    events, _, _ = detect_deposition_events(
        clean, aggregate, derivative, normalized, qc, dt, settings
    )
    assert len(events) == 1
    assert events.loc[0, "sensor_vote_count"] >= 2
    assert events.loc[0, "sensor_side_count"] == 2
    assert 95.0 <= events.loc[0, "trigger_time_s"] <= 110.0
