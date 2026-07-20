# Final Validation Report — v1.0.1

## Final data scope

- Three successful independent builds: W1 (140 A), W2 (180 A), and repeated successful W3 (220 A).
- 71 event-to-next-event forecasting records across four usable recording sequences.
- Failed first 220 A attempt and corrupted logger files are excluded from fitting and retained separately.
- Validation is leave-one-build-out; sequential records are not independent experiments.

## Primary result

The primary deployable model is **PhysicsResidualRidgeCausal**: MAE 19.23 °C, RMSE 26.24 °C, R² 0.736.
It reduces pooled MAE by **20.3%** relative to persistence (24.12 °C).
Schedule-aware results remain secondary because they require the next dwell interval to be known in advance.

## Build-wise held-out performance

| Build | n | Persistence MAE | Primary MAE | MAE improvement | Primary R² |
|---|---:|---:|---:|---:|---:|
| W1 | 26 | 19.48 | 18.01 | 7.6 | 0.734 |
| W2 | 23 | 19.34 | 15.67 | 19.0 | 0.847 |
| W3 | 22 | 34.61 | 24.41 | 29.5 | -0.102 |

The primary causal model reduces MAE for every held-out build. This is stronger evidence than a pooled-only improvement, although only three independent builds are available.

## Causal ablation

| Model | MAE (°C) | RMSE (°C) | Bias (°C) | R² |
|---|---:|---:|---:|---:|
| PhysicsResidualRidgeCausal | 19.23 | 26.24 | -1.89 | 0.736 |
| CoolingReheatTrend | 19.36 | 26.45 | -2.65 | 0.732 |
| CoolingOnly | 23.78 | 31.85 | -6.08 | 0.611 |
| CoolingPlusReheat | 23.91 | 31.56 | -1.52 | 0.618 |
| Persistence | 24.12 | 31.68 | 1.86 | 0.615 |

The cooling-only and cooling-plus-reheat variants remain close to persistence. The dominant gain appears only after the short-term previous-peak trend term is added; the residual Ridge correction then provides a small additional reduction in MAE. Therefore the improvement must not be attributed primarily to cooling plus reheating alone.

## Audited single-sensor event sensitivity

One reviewed W3-S1 event has one formal derivative vote, despite a physically plausible multi-channel thermal rise. It is retained as an explicitly audited event rather than silently passing the nominal two-vote rule. The following analysis reports both the retained and strict-exclusion cases.

| Scenario | n | Excluded rows | MAE | RMSE | R² |
|---|---:|---:|---:|---:|---:|
| all_audited_rows | 71 | 0 | 19.23 | 26.24 | 0.736 |
| exclude_single_vote_current_row | 70 | 1 | 19.42 | 26.42 | 0.735 |
| exclude_transitions_touching_single_vote_event | 69 | 2 | 19.61 | 26.60 | 0.734 |

Removing every transition that touches the audited single-vote event changes primary-model MAE by +1.9% relative to the full audited analysis. The main conclusion is therefore not driven by that event.

## W3 measurement and generalization caveat

W3 shows a substantial MAE reduction of 29.5% relative to persistence, but its primary-model R² is -0.102. A negative R² means the event-to-event variation is not reproduced reliably, even though absolute error is reduced.
W3 also changes its consensus composition across logger segments: S0 uses D1, D2 and U1, whereas S1 uses D2, U1 and U2 after reconnection and channel-quality filtering. No target crosses the segment boundary, so this does not create leakage, but it does introduce measurement-definition heterogeneity.
Accordingly, W3 should be described as improved in MAE, not as successful reconstruction of its thermal trend.

## Extreme-temperature residual behavior

The largest held-out absolute error is 74.66 °C. High targets (>=300 °C) tend to be underpredicted, while some low W3 targets are overpredicted. This regression-to-the-mean behavior limits use at thermal extremes and motivates uncertainty intervals or an out-of-domain warning in any control application.
Detailed build/band diagnostics and the largest-error records are saved as CSV files in this folder.

## Scientific interpretation and claim boundary

- The physics-guided causal model provides a reproducible improvement over persistence across all three held-out builds.
- The short-term thermal trend term supplies most of the ablation improvement; Ridge supplies only a modest residual correction.
- W3 remains the hardest generalization case because of sensor reconnection, changing channel composition and extreme peak variation.
- A full PDE-constrained PINN is not claimed: four thermocouple traces do not provide a spatial temperature field or uniquely identifiable boundary/source parameters.
- The completed deliverable is an audited proof-of-concept for next-layer thermal-peak forecasting, not a deployment-ready controller.
