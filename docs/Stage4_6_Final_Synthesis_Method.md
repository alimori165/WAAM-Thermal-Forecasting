# Stage 4.6 final synthesis method

Stage 4.6 does not fit another high-capacity model. It performs the final evidence lock.

## Separate target families

1. Stage 2–3: scalar next-event peak forecasting.
2. Stage 4.2: within-build complete thermocouple-trace reconstruction.
3. Stage 4.3: zero-shot cross-build trace transfer.
4. Stage 4.4–4.5: later trace prediction after early chronological calibration.

Metrics are compared only within the same target family and validation policy.

## Paired hybrid evidence

For the primary five-event calibration budget, event-level MAE differences are paired between the causal baseline and uncertainty-gated hybrid. A hierarchical bootstrap resamples independent builds and then future events within each sampled build. This preserves the fact that 61 future events do not represent 61 independent physical experiments.

## Uncertainty audit

The existing 90% event-balanced conformal intervals are evaluated without using future rows for training, tuning, gating or interval construction. Stage 4.6 reports empirical coverage and sharpness. High coverage with excessive width is explicitly classified as conservative rather than deployment-ready.

## Final lock

The causal physics-residual Ridge model remains the primary next-event peak forecaster. PINN products are retained for within-build reconstruction and safety-gated research use, with no full-field validation claim.
