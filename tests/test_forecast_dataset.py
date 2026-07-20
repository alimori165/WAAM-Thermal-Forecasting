import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from waam_thermal.features import build_next_layer_dataset


def test_targets_are_shifted_to_next_event():
    rows = []
    for event_id, peak in [(1, 100.0), (2, 120.0), (3, 140.0)]:
        row = {
            "sample": "Sample1",
            "event_id": event_id,
            "peak_time_s": event_id * 10.0,
            "consensus_peak_C": peak,
        }
        for channel in ("D1", "D2", "U1", "U2"):
            row[f"{channel}_peak_C"] = peak
        rows.append(row)
    result = build_next_layer_dataset(pd.DataFrame(rows))
    assert len(result) == 2
    assert result.loc[0, "target_next_D1_peak_C"] == 120.0
    assert result.loc[1, "target_next_D1_peak_C"] == 140.0
    assert result.loc[0, "target_next_consensus_peak_C"] == 120.0
