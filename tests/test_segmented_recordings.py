from __future__ import annotations

import pandas as pd

from waam_thermal.causal_features import build_causal_next_event_dataset


def test_next_event_targets_do_not_cross_recording_segments() -> None:
    rows = []
    for sequence_id, segment_id, peaks in [
        ("Sample3::A", "A", [100.0, 110.0]),
        ("Sample3::B", "B", [200.0, 220.0, 230.0]),
    ]:
        for event_id, peak in enumerate(peaks, start=1):
            rows.append({
                "sample": f"Sample3_Segment{segment_id}",
                "physical_sample": "Sample3",
                "recording_segment_id": segment_id,
                "sequence_id": sequence_id,
                "build_id": "W3",
                "event_id": event_id,
                "prediction_time_s": float(event_id * 10),
                "consensus_peak_C": peak,
            })
    result = build_causal_next_event_dataset(pd.DataFrame(rows))
    assert len(result) == 3
    assert set(result["sequence_id"]) == {"Sample3::A", "Sample3::B"}
    assert not ((result["sequence_id"] == "Sample3::A") & (result["target_next_consensus_peak_C"] == 200.0)).any()


def test_final_outputs_include_both_w3_segments() -> None:
    dataset = pd.read_csv("results/stage2_final/Causal_Next_Event_Dataset.csv")
    w3 = dataset.loc[dataset["build_id"] == "W3"]
    assert set(w3["recording_segment_id"].astype(str)) == {"S0", "S1"}
    assert len(w3) == 22
    assert not ((w3["recording_segment_id"] == "S0") & (w3["global_event_id"] >= 8)).any()
