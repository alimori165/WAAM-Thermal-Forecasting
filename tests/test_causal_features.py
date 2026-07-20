from __future__ import annotations

import pandas as pd

from waam_thermal.causal_features import CAUSAL_FEATURES, PROCESS_FEATURES, TARGET_COLUMN


def test_feature_manifest_contains_no_future_or_target_columns() -> None:
    forbidden_tokens = ("target_next", "forecast_horizon", "end_time", "cooling_rate")
    for column in [*PROCESS_FEATURES, *CAUSAL_FEATURES]:
        assert not any(token in column for token in forbidden_tokens)
    assert TARGET_COLUMN not in CAUSAL_FEATURES


def test_stage2_dataset_has_one_less_record_per_recording_sequence() -> None:
    events = pd.read_csv("results/stage2_final/Causal_Event_Features.csv")
    forecast = pd.read_csv("results/stage2_final/Causal_Next_Event_Dataset.csv")
    for sequence_id, group in events.groupby("sequence_id"):
        assert len(forecast.loc[forecast["sequence_id"] == sequence_id]) == len(group) - 1
