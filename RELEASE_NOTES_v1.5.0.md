# WAAM Thermal Forecasting v1.5.0

## Final audited research release

This release completes the planned WAAM thermal-modelling pipeline from raw four-channel thermocouple recordings to causal forecasting, physics-guided models, sensor-constrained PINNs, chronological adaptation, safe residual gating and final evidence synthesis.

## Experimental scope

- three successful independent ST37 WAAM walls;
- 140, 180 and 220 A process conditions;
- 0.6, 1.2 and 1.8 kJ/mm heat inputs;
- one double-pass and two single-pass deposition strategies;
- 76 accepted thermal cycles;
- 71 leakage-audited next-event forecasting records.

## Locked primary result

`PhysicsResidualRidgeCausal` is the final next-event peak model:

- MAE: 19.23 °C;
- RMSE: 26.24 °C;
- R²: 0.736;
- 20.3% lower MAE than persistence;
- lower MAE than persistence on each held-out build.

## PINN findings

- W2 sensor-constrained PINN held-out-event MAE: 16.12 °C;
- matched data-only MAE: 16.53 °C;
- cross-build conditional PINN did not beat the causal baseline;
- few-shot adaptation reduced zero-shot error but remained weaker than the causal model;
- the final uncertainty gate preserved the causal fallback and applied only bounded evidence-supported residual corrections.

## Safe hybrid result

After five early events of a new build:

- causal baseline MAE: 26.62 °C;
- gated hybrid MAE: 25.62 °C;
- pooled improvement: 3.77%;
- build/event bootstrap 95% interval: −0.62 to +2.65 °C;
- conclusion: promising but not statistically conclusive or deployment-ready.

## Software and reproducibility

- 51 automated tests;
- canonical WAAM geometry and thermocouple coordinates;
- raw-data provenance and explicit failed/rejected data separation;
- local gzip generation and Git exclusion for the large Stage 4.5 row-level prediction table;
- GitHub Actions CI, citation metadata, release metadata and publication guide;
- manuscript-ready figures, final model card and limitation documentation.
