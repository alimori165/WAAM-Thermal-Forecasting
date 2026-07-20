# Stage 4.5 — uncertainty-gated causal/PINN residual hybrid

## Design

The causal thermocouple baseline is the mandatory fallback. The zero-shot PINN is allowed to modify it only through a convex residual correction.
The residual blend coefficient is selected using only the first K chronological events of the held-out build.
Gate reliability is assessed with leave-one-calibration-event-out predictions; future test events are never used for tuning, gating, clipping, or interval calibration.
If the gate is closed, the hybrid prediction is exactly the causal baseline.

## Primary budget: first 5 events

- CausalBaseline: pooled future-event balanced MAE = 26.624 °C
- ZeroShotPINN: pooled future-event balanced MAE = 55.811 °C
- UngatedResidualBlend: pooled future-event balanced MAE = 25.622 °C
- UncertaintyGatedHybrid: pooled future-event balanced MAE = 25.622 °C
- Hybrid change versus causal baseline: 3.77%
- Hybrid change versus zero-shot PINN: 54.09%
- Gate-open builds: W1, W3

## Fold-level decisions

- W1: gate_open=True, alpha=0.45, reason=calibration_evidence_supports_correction; CausalBaseline=28.43 °C, ZeroShotPINN=54.41 °C, UngatedResidualBlend=27.42 °C, UncertaintyGatedHybrid=27.42 °C.
- W2: gate_open=False, alpha=0.00, reason=insufficient_oof_improvement;nonpositive_median_alpha; CausalBaseline=33.42 °C, ZeroShotPINN=69.02 °C, UngatedResidualBlend=33.42 °C, UncertaintyGatedHybrid=33.42 °C.
- W3: gate_open=True, alpha=0.15, reason=calibration_evidence_supports_correction; CausalBaseline=17.64 °C, ZeroShotPINN=44.30 °C, UngatedResidualBlend=15.65 °C, UncertaintyGatedHybrid=15.65 °C.

## Interpretation

This stage does not assume that a PINN is always safer than a simple causal predictor. The correction is explicitly rejected when early-build out-of-fold evidence is insufficient or unstable.
The prediction intervals are calibrated from leave-one-event-out residuals on the early calibration events and should be interpreted as exploratory because only three independent builds are available.
The approach is leakage-free at the build and chronological-event levels, but it is not a substitute for validation on additional physical builds or independent spatial temperature measurements.