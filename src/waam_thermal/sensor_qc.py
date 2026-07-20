from __future__ import annotations

import numpy as np
import pandas as pd

CHANNELS = ("D1", "D2", "U1", "U2")


def build_sensor_qc(
    clean: pd.DataFrame,
    dt: float,
    diagnostics: dict[str, dict[str, float]],
    baseline_window_s: float,
    channel_weight_overrides: dict[str, float] | None = None,
    channel_override_notes: dict[str, str] | None = None,
) -> pd.DataFrame:
    """Create channel-level QC and apply documented file-specific overrides.

    The automatic QC is retained for auditability. Documented overrides are then
    applied because hot logger restarts can produce legitimate baseline offsets,
    while known reconnection failures may not be detectable from a whole-file
    summary alone.
    """
    n_baseline = max(5, int(round(baseline_window_s / dt)))
    baselines = {ch: float(np.median(clean[ch].iloc[:n_baseline])) for ch in CHANNELS}
    common_baseline = float(np.median(list(baselines.values())))
    overrides = channel_weight_overrides or {}
    override_notes = channel_override_notes or {}

    rows: list[dict] = []
    for channel in CHANNELS:
        y = clean[channel].to_numpy(dtype=float)
        baseline = baselines[channel]
        q01, q10, q90, q99 = np.percentile(y, [1, 10, 90, 99])
        dynamic_range = float(q99 - q01)
        response_score = dynamic_range
        baseline_deviation = float(abs(baseline - common_baseline))
        unique_ratio = float(len(np.unique(np.round(y, 4))) / max(len(y), 1))

        automatic_status = "good"
        automatic_warnings: list[str] = []
        if diagnostics[channel]["invalid_fraction"] > 0.20 or dynamic_range < 2.0:
            automatic_status = "bad"
            automatic_warnings.append("insufficient_valid_dynamic_signal")
        else:
            if baseline_deviation > 20.0:
                automatic_status = "warning"
                automatic_warnings.append("initial_baseline_inconsistent_with_other_channels")
            if diagnostics[channel]["longest_constant_run_s"] > 30.0:
                automatic_status = "warning"
                automatic_warnings.append("long_constant_run")
            if unique_ratio < 0.01:
                automatic_status = "warning"
                automatic_warnings.append("strong_quantization_or_low_unique_ratio")

        if automatic_status == "good":
            automatic_weight = 1.0
        elif "initial_baseline_inconsistent_with_other_channels" in automatic_warnings:
            automatic_weight = 0.10
        elif automatic_status == "warning":
            automatic_weight = 0.50
        else:
            automatic_weight = 0.0

        if channel in overrides:
            model_weight = float(overrides[channel])
            status = "excluded_by_documented_override" if model_weight <= 0 else "included_by_documented_override"
            override_applied = True
        else:
            model_weight = automatic_weight
            status = automatic_status
            override_applied = False

        warnings = list(automatic_warnings)
        if channel in override_notes:
            warnings.append(str(override_notes[channel]))

        rows.append(
            {
                "channel": channel,
                "baseline_C": baseline,
                "baseline_deviation_C": baseline_deviation,
                "minimum_C": float(np.min(y)),
                "maximum_C": float(np.max(y)),
                "q01_C": float(q01),
                "q99_C": float(q99),
                "dynamic_range_C": dynamic_range,
                "response_score": response_score,
                "unique_ratio": unique_ratio,
                "invalid_fraction": diagnostics[channel]["invalid_fraction"],
                "spike_fraction": diagnostics[channel]["spike_fraction"],
                "longest_constant_run_s": diagnostics[channel]["longest_constant_run_s"],
                "frozen_tail_trimmed_s": diagnostics[channel].get("frozen_tail_trimmed_s", 0.0),
                "automatic_status": automatic_status,
                "automatic_model_weight": automatic_weight,
                "status": status,
                "model_weight": model_weight,
                "override_applied": int(override_applied),
                "warning": ";".join(warnings),
            }
        )
    return pd.DataFrame(rows)


def build_declared_sensor_mapping(sensor_mapping: dict) -> pd.DataFrame:
    """Return the experimenter-supported working thermocouple geometry."""
    records: list[dict] = []
    for channel in CHANNELS:
        item = sensor_mapping[channel]
        records.append(
            {
                "channel": channel,
                "side_label": str(item["side"]),
                "declared_role": str(item["role"]),
                "lateral_offset_mm": float(item["lateral_offset_mm"]),
                "absolute_offset_mm": abs(float(item["lateral_offset_mm"])),
                "depth_mm": float(item["depth_mm"]),
                "mapping_status": "justified_working_assumption",
                "mapping_basis": "experimenter recollection plus relative thermal response",
            }
        )
    return pd.DataFrame(records)


def infer_near_far_mapping(qc: pd.DataFrame) -> pd.DataFrame:
    """Legacy data-only near/far inference retained for comparison only."""
    records: list[dict] = []
    for side in ("D", "U"):
        pair = qc[qc["channel"].str.startswith(side)].copy()
        if len(pair) != 2:
            raise ValueError(f"Expected two channels on side {side}")
        pair = pair.sort_values("response_score", ascending=False).reset_index(drop=True)
        high, low = pair.iloc[0], pair.iloc[1]
        confidence = float(
            max(high["response_score"] - low["response_score"], 0.0)
            / max(abs(high["response_score"]), 1e-9)
        )
        confidence_label = "high" if confidence >= 0.30 else ("medium" if confidence >= 0.12 else "low")
        records.extend(
            [
                {
                    "channel": high["channel"],
                    "side_label": side,
                    "inferred_role": f"{side}_near",
                    "mapping_confidence": confidence_label,
                    "mapping_confidence_score": confidence,
                    "mapping_basis": "larger robust thermal response within side pair",
                },
                {
                    "channel": low["channel"],
                    "side_label": side,
                    "inferred_role": f"{side}_far",
                    "mapping_confidence": confidence_label,
                    "mapping_confidence_score": confidence,
                    "mapping_basis": "smaller robust thermal response within side pair",
                },
            ]
        )
    return pd.DataFrame(records)
