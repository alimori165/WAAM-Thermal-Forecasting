# Stage 4.5 — uncertainty-gated causal/PINN hybrid

## Purpose

Stage 4.5 treats the causal thermocouple baseline as the safe prediction and permits a PINN correction only when early chronological events from the new build provide out-of-fold evidence that the correction is useful.

## Hybrid equation

For a zero-shot PINN prediction `T_PINN` and causal baseline `T_base`, the candidate hybrid is:

`T_hybrid = T_base + alpha * clip(T_PINN - T_base)`

where `alpha` is restricted to `[0, 1]`. Therefore the hybrid cannot extrapolate beyond a bounded convex correction toward the PINN.

## Leakage control

1. The conditional PINN checkpoint was trained on the other two physical builds.
2. Only the first K chronological events of the held-out build are used for calibration.
3. Gate evidence is computed using leave-one-calibration-event-out predictions.
4. All later events are untouched future-test data.
5. If the gate is closed, the hybrid equals the causal baseline exactly.

## Gate criteria

The gate opens only when:

- at least five calibration events are available;
- leave-one-event-out event-balanced MAE improves by at least 5%;
- the median selected blend coefficient is positive;
- the interquartile range of selected coefficients is at most 0.15.

## Uncertainty

A 90% exploratory conformal half-width is estimated from leave-one-event-out calibration residuals, with equal total weight assigned to each event. With three independent builds, interval coverage is descriptive rather than a final industrial guarantee.
