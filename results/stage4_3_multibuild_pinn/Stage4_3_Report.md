# Stage 4.3 — nested conditional multi-build sensor-constrained PINN

## Validation design

The outer loop withholds one complete physical build. Within the two remaining builds, every fifth audited thermal event is reserved for inner checkpoint and model selection.
No outer held-out-build temperature row is used for fitting, early stopping, or choosing between the causal baseline, data-only network, and PINN.
The held-out event still supplies its causal pre-trigger thermocouple baseline; this is not a sensor-free zero-shot model.

## Pooled outer-test results

- Causal baseline event-balanced MAE: 32.531 °C
- Conditional data-only event-balanced MAE: 64.685 °C
- Conditional PINN event-balanced MAE: 62.579 °C
- Nested-selected event-balanced MAE: 62.579 °C
- PINN change versus data-only: 3.26%
- PINN change versus causal baseline: -92.37%
- Nested-selected change versus causal baseline: -92.37%

## Fold interpretation

- W1: selected ConditionalPINN; PINN vs data-only 9.42%; PINN vs causal baseline -62.83%; process extrapolation; unseen pass-count regime.
- W2: selected ConditionalDataOnly; PINN vs data-only 0.00%; PINN vs causal baseline -78.20%; interpolation.
- W3: selected ConditionalDataOnly; PINN vs data-only 0.00%; PINN vs causal baseline -178.65%; process extrapolation.

## Scientific interpretation

The PINN is a real physics-constrained model, but strict cross-build transfer failed: the causal pre-trigger baseline outperformed all learned candidates in every outer fold.
Inner event validation strongly favored the learned models, yet that choice did not transfer to a new physical build. This is direct evidence of build-level distribution shift and shows why row-level or within-build validation would be misleading.
The nested selector is retained as a diagnostic only and is not recommended for deployment.
Only three independent builds are available. W2 is process interpolation when withheld; W1 and W3 require extrapolation, and W1 introduces an unseen double-pass regime.
Spatial contours remain physics-consistent reconstructions anchored at four thermocouple locations, not FEM-validated temperature fields.