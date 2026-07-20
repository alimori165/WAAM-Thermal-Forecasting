# Stage 4.4 — few-shot chronological PINN adaptation

## Design

For each physical build, the Stage 4.3 PINN trained on the other two builds is adapted only with the first K chronological thermal events of the new build.
All later events remain untouched future-test data. No future row is used for fitting, checkpoint selection, or choosing the reported model.
The adapter has only five bounded parameters: event-delta gain, temperature offset, side asymmetry, layer-progress slope, and trigger-time shift.

## Primary budget: first 5 events

- CausalBaseline: pooled future-event balanced MAE = 26.624 °C
- ZeroShotPINN: pooled future-event balanced MAE = 55.811 °C
- FewShotDataAdapter: pooled future-event balanced MAE = 34.211 °C
- FewShotPINNAdapter: pooled future-event balanced MAE = 44.242 °C
- Best primary model: CausalBaseline (26.624 °C)
- Few-shot PINN change versus zero-shot PINN: 20.73%
- Few-shot PINN change versus causal baseline: -66.17%

## Fold-level primary results

- W1: CausalBaseline=28.43 °C, ZeroShotPINN=54.41 °C, FewShotDataAdapter=37.72 °C, FewShotPINNAdapter=45.33 °C; best=CausalBaseline.
- W2: CausalBaseline=33.42 °C, ZeroShotPINN=69.02 °C, FewShotDataAdapter=41.75 °C, FewShotPINNAdapter=55.62 °C; best=CausalBaseline.
- W3: CausalBaseline=17.64 °C, ZeroShotPINN=44.30 °C, FewShotDataAdapter=22.42 °C, FewShotPINNAdapter=31.55 °C; best=CausalBaseline.

## Interpretation

This is an online-calibration scenario, not zero-shot generalization. Early thermocouple histories from the new build are intentionally used to adapt a very low-capacity calibration layer.
The full neural field remains frozen, reducing overfitting risk with only a few events. Physics-constrained and data-only adaptation are reported separately to isolate the effect of physics during calibration.
Early adaptation reduced the zero-shot PINN error, but neither learned adapter surpassed the causal thermocouple baseline on W1, W2, or W3.
Only three independent builds are available, so results remain proof-of-concept evidence rather than an industrial generalization claim.