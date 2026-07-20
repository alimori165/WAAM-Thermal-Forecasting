# Final Stage 2: Segmented, Leakage-Aware Next-Layer Forecasting

Stage 2 forecasts the **next observable deposition event** after the current
thermal peak. Features are truncated at the current event peak; post-peak cooling,
event-end boundaries, and the future forecast horizon are not used as model inputs.

## Dataset

- Forecasting records: **71**
- Independent builds: **3**
- Independent recording sequences: **4**
- Validation: leave-one-build-out (W1, W2, and W3 held out in turn)
- W1 and W3 logger-restart segments are separate sequences; no target crosses a reconnection boundary.
- W1 events are interpreted as thermal layer cycles; each cycle contains two opposite-direction deposition passes.

## Pooled held-out performance

| Model | n | MAE (°C) | RMSE (°C) | Bias (°C) | R² |
|---|---:|---:|---:|---:|---:|
| MLPDeltaEnsemble | 71 | 24.10 | 32.43 | -3.16 | 0.597 |
| Persistence | 71 | 24.12 | 31.68 | 1.86 | 0.615 |
| RidgeDeltaCausal | 71 | 25.60 | 35.41 | -2.70 | 0.519 |
| RidgeCausal | 71 | 28.20 | 37.64 | -2.75 | 0.457 |
| RidgeProcess | 71 | 42.19 | 52.53 | -7.23 | -0.058 |
| DummyMean | 71 | 46.07 | 57.21 | -1.13 | -0.255 |

The lowest pooled held-out MAE was obtained by **MLPDeltaEnsemble** (24.10 °C). This ranking is exploratory because only three
independent builds are available.

## Held-out build metrics

| Held-out build | Model | MAE (°C) | RMSE (°C) | R² |
|---|---|---:|---:|---:|
| W1 | MLPDeltaEnsemble | 17.47 | 21.87 | 0.780 |
| W1 | RidgeDeltaCausal | 18.69 | 24.10 | 0.732 |
| W1 | RidgeCausal | 19.16 | 26.30 | 0.681 |
| W1 | Persistence | 19.48 | 25.42 | 0.702 |
| W1 | RidgeProcess | 40.60 | 52.11 | -0.252 |
| W1 | DummyMean | 44.95 | 58.97 | -0.603 |
| W2 | RidgeDeltaCausal | 19.01 | 23.23 | 0.822 |
| W2 | Persistence | 19.34 | 23.39 | 0.820 |
| W2 | MLPDeltaEnsemble | 20.89 | 25.21 | 0.791 |
| W2 | RidgeCausal | 25.82 | 33.20 | 0.637 |
| W2 | RidgeProcess | 45.41 | 55.05 | 0.001 |
| W2 | DummyMean | 45.87 | 55.67 | -0.021 |
| W3 | Persistence | 34.61 | 43.62 | -0.989 |
| W3 | MLPDeltaEnsemble | 35.28 | 46.52 | -1.262 |
| W3 | RidgeDeltaCausal | 40.64 | 52.88 | -1.923 |
| W3 | RidgeProcess | 40.72 | 50.28 | -1.643 |
| W3 | RidgeCausal | 41.37 | 51.00 | -1.719 |
| W3 | DummyMean | 47.62 | 56.67 | -2.357 |

## Interpretation limits

- The 71 event-to-event records are not independent experiments; the true
  independent sample size is three builds.
- Process settings are constant within each build, so held-out-build prediction
  requires extrapolation to an unseen process condition.
- The MLP is reported as a multi-seed ensemble because initialization uncertainty
  is material for this small dataset.
- These results are baselines for Stage 3 physics-guided modelling, not evidence
  of deployment-ready closed-loop control.
