# Results

## Audited dataset

- 3 successful independent WAAM builds;
- 76 accepted thermal cycles;
- 71 event-to-next-event forecasting records;
- 4 usable recording sequences for forecasting;
- no target crosses a recording restart;
- failed and corrupted recordings excluded from main fitting.

## Strictly causal next-event peak forecasting

The final primary model is `PhysicsResidualRidgeCausal`.

| Metric | Value |
|---|---:|
| MAE | 19.23 °C |
| RMSE | 26.24 °C |
| bias | −1.89 °C |
| R² | 0.736 |
| MAE improvement vs persistence | 20.3% |

### Held-out build results

| Build | Records | Persistence MAE | Primary MAE | Relative MAE improvement | Primary R² |
|---|---:|---:|---:|---:|---:|
| W1 | 26 | 19.48 °C | 18.01 °C | 7.6% | 0.734 |
| W2 | 23 | 19.34 °C | 15.67 °C | 19.0% | 0.847 |
| W3 | 22 | 34.61 °C | 24.41 °C | 29.5% | −0.102 |

W3 improves in absolute error but does not reproduce event-to-event variation reliably. The W3 measurement definition also changes across logger segments because the valid sensor composition changes after reconnection.

## Causal ablation

| Model | MAE | Interpretation |
|---|---:|---|
| Persistence | 24.12 °C | current peak carried forward |
| CoolingOnly | 23.78 °C | little gain over persistence |
| CoolingPlusReheat | 23.91 °C | little gain over persistence |
| CoolingReheatTrend | 19.36 °C | dominant gain after short-term trend is introduced |
| PhysicsResidualRidgeCausal | 19.23 °C | small additional residual correction |

## Schedule-aware model

`PhysicsMemoryScheduleAware` achieved 18.14 °C MAE. This result is not presented as the primary causal result because it uses the future deposition interval.

## Within-build W2 PINN

Complete thermal events 5, 10, 15 and 20 were withheld.

| Model | MAE | RMSE | bias | R² |
|---|---:|---:|---:|---:|
| Data-only event network | 16.53 °C | 27.69 °C | +6.23 °C | 0.631 |
| Sensor-constrained PINN | 16.12 °C | 27.30 °C | −1.24 °C | 0.642 |

The PINN improved MAE by 2.43% and substantially reduced bias. Temperature contours away from thermocouple coordinates remain unvalidated.

## Cross-build PINN transfer

Under strict leave-one-complete-build-out testing:

| Model | Event-balanced MAE |
|---|---:|
| Causal pre-trigger baseline | 32.53 °C |
| Conditional data-only network | 64.68 °C |
| Conditional PINN | 62.58 °C |

The PINN slightly improved over the matched neural network but remained much worse than the causal sensor baseline. This result demonstrates build-level distribution shift and limited identifiability from three independent walls.

## Few-shot adaptation

Using the first five events of each held-out build:

| Model | Future event-balanced MAE |
|---|---:|
| Causal baseline | 26.62 °C |
| Zero-shot PINN | 55.81 °C |
| Few-shot data adapter | 34.21 °C |
| Few-shot PINN adapter | 44.24 °C |

Few-shot PINN adaptation improved on zero-shot transfer by 20.73% but did not beat the causal baseline.

## Uncertainty-gated hybrid

With five early calibration events:

| Model | Future event-balanced MAE |
|---|---:|
| Causal baseline | 26.62 °C |
| Uncertainty-gated hybrid | 25.62 °C |

Gate decisions:

- W1: open, `alpha = 0.45`;
- W2: closed, `alpha = 0`;
- W3: open, `alpha = 0.15`.

The pooled relative improvement was 3.77%. The build/event hierarchical-bootstrap 95% interval for mean paired improvement was −0.62 to +2.65 °C, so the improvement is not conclusive at the physical-build cluster level.

## Uncertainty audit

- nominal coverage: 90%;
- event-balanced empirical coverage: approximately 97.2%;
- mean interval width: approximately 211.5 °C;
- deployment-ready: no.

The intervals are conservative but insufficiently sharp.

## Final recommendation

- Primary WAAM next-event peak model: `PhysicsResidualRidgeCausal`.
- Secondary model when the future dwell interval is known: `PhysicsMemoryScheduleAware`.
- PINN use: supported for exploratory within-build sensor-constrained reconstruction.
- Cross-build PINN use: only behind the causal fallback gate.
