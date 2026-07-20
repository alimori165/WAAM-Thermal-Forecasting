# Stage 4.4 few-shot chronological PINN adaptation

Stage 4.4 tests a practical online-calibration scenario. A conditional PINN is first trained without any data from the target physical build. The first 3, 5, or 8 chronological thermal events of the new build are then used to fit a bounded five-parameter adapter while the full neural field remains frozen.

The five adapter parameters are:

1. gain applied to the event-induced temperature rise above the causal baseline;
2. global temperature bias;
3. D-side/U-side asymmetry;
4. layer-progress drift;
5. trigger-time alignment shift.

All events after the calibration budget are held out as future-test events. They are not used for training, early stopping, or model selection. Data-only adaptation and physics-constrained adaptation are reported separately.

This stage is a sensor-assisted few-shot model. It is not a sensor-free or zero-shot claim, and the reconstructed field is not asserted to be FEM-validated away from the four thermocouple locations.
