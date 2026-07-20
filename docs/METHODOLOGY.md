# Methodology

## 1. Thermocouple preprocessing and event detection

The pipeline parses each logger segment independently, checks channel baselines and physical ranges, applies robust smoothing, and builds a weighted aggregate temperature signal. Candidate deposition events are obtained from a multi-channel derivative consensus and accepted only after temperature-rise and recording-boundary checks.

Expected layer count is treated as metadata and never used to force the detector to return a preselected number of events.

## 2. Leakage control

The forecasting target is the next accepted thermal-cycle consensus peak. To prevent leakage:

1. features are computed only from data available at the current event cutoff;
2. targets are shifted only within the same recording sequence;
3. logger restarts and uncertain reconnection gaps are never bridged;
4. model selection is nested inside the training builds when required;
5. outer validation holds out one complete physical build;
6. few-shot stages use only the earliest chronological events of the held-out build for adaptation;
7. all later events remain untouched until final testing.

## 3. Stage 2: causal baselines

Stage 2 compares persistence, regularised linear models and a small MLP ensemble. Models use process descriptors and causal thermal-history features. Leave-one-build-out evaluation is used throughout.

The MLP did not materially improve on persistence, which motivated explicit thermal-memory modelling instead of increasing network complexity.

## 4. Stage 3: physics-guided thermal memory

The lumped thermal-memory model approximates the next peak as the combination of:

- exponential cooling toward ambient temperature;
- an effective reheating contribution;
- short-term previous-peak trend;
- an optional residual Ridge or MLP correction.

Two model families are reported separately:

- **causal** models use only the previous observed trigger interval as a schedule proxy;
- **schedule-aware** models use the actual next forecast horizon and are only valid when this future interval is known.

Ablation showed that most improvement appeared after adding the previous-peak trend. Cooling and reheating alone remained close to persistence.

## 5. Stage 4.2: sensor-constrained inverse PINN

A transverse-depth neural temperature field is trained for W2 using the four sensor coordinates and complete thermal-event windows. Events 5, 10, 15 and 20 are withheld in full.

The loss combines:

- thermocouple data mismatch;
- transient heat-equation residual;
- Gaussian top heat-flux boundary residual;
- convection and radiation terms;
- effective bottom heat-loss residual;
- APDL-derived priors on thermal diffusivity and other parameters.

The network estimates effective thermal diffusivity, convection and arc efficiency. These are model-effective inverse parameters, not uniquely identified material constants.

## 6. Stage 4.3: strict conditional PINN transfer

A process-conditioned PINN is trained on two builds and tested on the third. Checkpoint and component selection use only inner validation events from the training builds. The held-out build contributes only the causal pre-trigger state required by the task.

This experiment produced a negative transfer result: both conditional neural models were worse than the simple causal baseline on each held-out wall.

## 7. Stage 4.4: few-shot adaptation

A frozen conditional network is adapted using the first 3, 5 or 8 events of a new build. Only five bounded adapter parameters are trained. All subsequent events form the test set.

Adaptation reduced zero-shot error but did not consistently beat the causal baseline.

## 8. Stage 4.5: uncertainty-gated hybrid

The safe hybrid preserves the causal prediction and applies a bounded convex PINN residual only when leave-one-calibration-event-out diagnostics support the correction:

`T_hybrid = T_causal + alpha × clip(T_PINN − T_causal)`

The gate can set `alpha = 0`, guaranteeing complete fallback to the causal model when evidence is insufficient. Exploratory event-balanced conformal intervals quantify disagreement but are currently too wide for deployment.

## 9. Stage 4.6: evidence synthesis

The final stage separates incompatible task families, performs build-aware paired bootstrap analysis, audits interval coverage and sharpness, and locks the final model recommendations and claim boundary.
