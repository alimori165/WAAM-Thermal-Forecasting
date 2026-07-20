# Final Stage 3: Physics-Guided Thermal-Memory Forecasting

This stage adds a robust lumped thermal-memory model before the machine-learning
residual correction. It is intentionally **not called a full PINN**: the current
thermocouple records do not provide a spatial temperature field or fully documented
heat-source geometry sufficient for a defensible PDE-constrained PINN.

## Physics model

The training-only model is:

`T_next = T_inf + (T_current - T_inf) exp(-Δt/τ) + Q_eff + g ΔT_previous`

where τ is an effective thermal-memory time constant, Q_eff is an empirical
reheating increment, and g represents short-term peak trend. Parameters are fitted
inside each leave-one-build-out training fold using robust nonlinear least squares.

## Two operating assumptions

- **Causal interval proxy:** uses the previous deposition interval as the estimate of
  the next interval. It does not use the future event timestamp.
- **Schedule-aware:** uses the measured next-event interval retrospectively. This is
  deployable only when the next deposition/dwell schedule is known in advance.
  It must not be presented as fully causal otherwise.

## Dataset and validation

- Event-to-event records: **71**
- Independent builds: **3**
- Recording sequences: **4**
- Validation: leave-one-build-out
- No target crosses a logger-reconnection boundary in W1 or W3.

## Pooled held-out performance

| Model | n | MAE (°C) | RMSE (°C) | Bias (°C) | R² |
|---|---:|---:|---:|---:|---:|
| PhysicsMemoryScheduleAware | 71 | 18.14 | 24.55 | -1.08 | 0.769 |
| PhysicsResidualRidgeCausal | 71 | 19.23 | 26.24 | -1.89 | 0.736 |
| PhysicsResidualMLPScheduleAware | 71 | 19.25 | 25.21 | 1.58 | 0.756 |
| PhysicsMemoryCausal | 71 | 19.36 | 26.45 | -2.65 | 0.732 |
| PhysicsResidualRidgeScheduleAware | 71 | 20.15 | 26.98 | 3.65 | 0.721 |
| Persistence | 71 | 24.12 | 31.68 | 1.86 | 0.615 |

The lowest pooled MAE is **PhysicsMemoryScheduleAware** at **18.14 °C**.
The best model without the future event interval is **PhysicsResidualRidgeCausal** at **19.23 °C**.

## Held-out build performance

| Held-out build | Model | MAE (°C) | RMSE (°C) | R² |
|---|---|---:|---:|---:|
| W1 | PhysicsResidualMLPScheduleAware | 15.16 | 18.76 | 0.838 |
| W1 | PhysicsMemoryScheduleAware | 15.29 | 19.49 | 0.825 |
| W1 | PhysicsResidualRidgeScheduleAware | 15.32 | 19.37 | 0.827 |
| W1 | PhysicsResidualRidgeCausal | 18.01 | 24.02 | 0.734 |
| W1 | PhysicsMemoryCausal | 18.04 | 24.29 | 0.728 |
| W1 | Persistence | 19.48 | 25.42 | 0.702 |
| W2 | PhysicsResidualRidgeCausal | 15.67 | 21.57 | 0.847 |
| W2 | PhysicsMemoryCausal | 15.89 | 21.63 | 0.846 |
| W2 | PhysicsResidualMLPScheduleAware | 16.24 | 21.88 | 0.842 |
| W2 | PhysicsResidualRidgeScheduleAware | 16.42 | 22.07 | 0.839 |
| W2 | PhysicsMemoryScheduleAware | 16.48 | 22.19 | 0.838 |
| W2 | Persistence | 19.34 | 23.39 | 0.820 |
| W3 | PhysicsMemoryScheduleAware | 23.24 | 31.32 | -0.025 |
| W3 | PhysicsResidualRidgeCausal | 24.41 | 32.47 | -0.102 |
| W3 | PhysicsMemoryCausal | 24.56 | 32.75 | -0.121 |
| W3 | PhysicsResidualMLPScheduleAware | 27.22 | 33.69 | -0.186 |
| W3 | PhysicsResidualRidgeScheduleAware | 29.78 | 37.36 | -0.459 |
| W3 | Persistence | 34.61 | 43.62 | -0.989 |

## W3 reporting caveat

The primary causal model reduces W3 MAE by 29.5% relative to persistence, but its held-out W3 R² is -0.102.
This negative R² means event-to-event variation is not reproduced reliably. W3 should therefore be described as improved in absolute error, not as successful thermal-trend reconstruction.
W3 also changes valid sensor composition across logger segments after reconnection: S0 uses D1/D2/U1, while S1 uses D2/U1/U2. No target crosses the segment boundary, so this is measurement heterogeneity rather than leakage.

## Fitted physics parameters

| Held-out build | Model | τ (s) | Q_eff (°C) | trend gain |
|---|---|---:|---:|---:|
| W1 | PhysicsMemoryCausal | 2507.9 | 25.83 | -0.652 |
| W1 | PhysicsMemoryScheduleAware | 3246.8 | 20.63 | -0.536 |
| W2 | PhysicsMemoryCausal | 3241.8 | 20.41 | -0.659 |
| W2 | PhysicsMemoryScheduleAware | 2636.0 | 24.63 | -0.539 |
| W3 | PhysicsMemoryCausal | 5725.7 | 8.26 | -0.457 |
| W3 | PhysicsMemoryScheduleAware | 3342.2 | 20.31 | -0.344 |

## Scientific limits

- Only three independent builds are available; sequential event records are not independent experiments.
- W1 events are thermal layer cycles containing two opposite-direction overlapping passes.
- Q_eff is a fitted temperature increment, not arc efficiency or volumetric heat flux.
- The schedule-aware ranking benefits from knowing the next event interval. Report it separately from causal models.
- A full spatial PINN remains a later stage requiring sensor coordinates, deposition timing, and spatial/FEM temperature samples.
