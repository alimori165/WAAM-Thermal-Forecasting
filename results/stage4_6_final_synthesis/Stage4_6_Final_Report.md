# Stage 4.6 — Final evidence synthesis and project lock

## Why the results are separated into tasks

Stage 3 predicts one scalar target: the next thermal-event peak. Stages 4.2–4.5 reconstruct or predict complete thermocouple traces. Their MAE values must not be ranked against each other as though they were the same target. The final decision is therefore made separately for each use case.

## Locked model decisions

| use_case | recommended_model | reference_MAE_C | decision |
|---|---|---|---|
| Predict the next layer/event peak before the next deposition | PhysicsResidualRidgeCausal | 19.235 | primary locked model |
| Plan the next peak when the next dwell interval is already known | PhysicsMemoryScheduleAware | 18.141 | secondary; report separately from causal results |
| Reconstruct withheld thermal traces within an already observed W2 build | W2 Sensor-Constrained PINN | 16.124 | research reconstruction only; spatial field remains unvalidated |
| Predict later thermal traces of a new build after five early events | Uncertainty-Gated Hybrid with mandatory causal fallback | 25.622 | best safety-oriented proof-of-concept; not deployment-ready |
| Generate a validated full 2D/3D temperature field away from sensors | None with current evidence |  | claim prohibited |

## Next-event peak forecasting

The final primary model is **PhysicsResidualRidgeCausal**, with LOBO MAE 19.235 °C. It remains the operationally defensible choice because it does not use the future dwell interval. The schedule-aware PhysicsMemory model reaches 18.141 °C, but must be reported separately.

## PINN conclusions

Within W2, the sensor-constrained PINN achieved held-out-event MAE 16.124 °C versus 16.525 °C for the matched data-only network. This supports a modest within-build physics regularization effect, not a validated spatial field.

Strict cross-build testing showed that an unconstrained conditional PINN and a few-shot PINN adapter were inferior to the causal baseline. Stage 4.5 therefore preserves the baseline and permits only a bounded residual correction when early-build evidence opens the gate.

## Stage 4.5 paired evidence

At the primary five-event budget, the pooled event-balanced MAE changed from 26.624 °C to 25.622 °C, a 3.77% reduction.
Across 61 future events, the mean paired event-MAE improvement was 1.003 °C. The hierarchical build/event bootstrap 95% interval was [-0.618, 2.652] °C. Because this interval includes zero, superiority over the fallback is **not statistically conclusive at the independent-build level**.

## Uncertainty audit

The nominal 90% intervals achieved 97.2% event-balanced empirical coverage, but their mean width was 211.5 °C. The intervals are therefore conservative but insufficiently sharp for control or deployment.

| heldout_build | event_balanced_coverage | mean_interval_width_C | event_balanced_MAE_C | width_to_twice_MAE_ratio |
|---|---|---|---|---|
| W1 | 0.982 | 178.134 | 27.419 | 3.248 |
| W2 | 0.979 | 331.337 | 33.422 | 4.957 |
| W3 | 0.952 | 79.824 | 15.645 | 2.551 |

## Final claim boundary

Supported claim: an audited proof-of-concept for causal next-event peak forecasting, within-build sensor-constrained PINN reconstruction, and a safety-gated early-build hybrid.

Unsupported claims: industrial readiness, sensor-free operation, validated 2D/3D field accuracy, broad process generalization, or guaranteed hybrid improvement on each future event.

## Final conclusion

The causal physics-guided next-event model is the final primary forecasting model. The PINN is supported for within-build sensor-constrained reconstruction, while cross-build use must remain behind a causal fallback gate. The Stage 4.5 hybrid provides a small pooled improvement, but its build-cluster bootstrap interval includes zero and its intervals are too wide for deployment.

Stage 4.6 closes the planned research pipeline. Additional work is optional expansion rather than a required continuation of the current project.