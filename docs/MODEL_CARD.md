# Model Card

## Project name

WAAM Thermal Forecasting

## Primary model

`PhysicsResidualRidgeCausal`

## Intended use

Research-grade prediction of the next accepted thermal-cycle consensus peak in multi-layer Wire Arc Additive Manufacturing, using thermocouple measurements and known process descriptors available up to the current event.

## Out-of-scope use

- closed-loop safety-critical control;
- sensor-free prediction;
- other alloys, geometries or WAAM systems without external validation;
- full spatial-field prediction;
- defect, microstructure or residual-stress prediction;
- extrapolation beyond the tested current and heat-input range.

## Training and validation data

Three successful ST37 WAAM walls:

- W1: 140 A, 0.6 kJ/mm, double-pass layers;
- W2: 180 A, 1.2 kJ/mm, single-pass layers;
- W3: 220 A, 1.8 kJ/mm, single-pass layers.

The final forecasting dataset contains 71 sequential records. Independent sample size is three physical builds.

Validation is leave-one-complete-build-out. Logger restarts remain separate sequences.

## Inputs

- current-event consensus and channel peaks;
- causal pre-trigger temperature statistics;
- previous trigger interval;
- previous-peak trend;
- current, voltage, travel speed, heat input and pass descriptors.

No future event timing or target-derived variable is used by the primary causal model.

## Output

Predicted next-event consensus peak temperature in degrees Celsius.

## Performance

- pooled LOBO MAE: 19.23 °C;
- RMSE: 26.24 °C;
- bias: −1.89 °C;
- R²: 0.736;
- MAE improvement over persistence: 20.3%.

## Known limitations

- only three independent builds;
- W1 has a different pass regime;
- W3 channel composition changes across logger segments;
- W3 has negative held-out R² despite lower MAE;
- high-temperature targets are often underpredicted;
- maximum held-out absolute error is approximately 74.66 °C;
- predictions depend on valid thermocouple state and audited event detection.

## PINN subsystem

The W2 sensor-constrained PINN is an exploratory within-build reconstruction model. It is not the primary deployment model and does not establish validated temperature accuracy away from the four sensors.

The cross-build PINN is retained for research because its negative transfer result motivated a safe uncertainty gate. It must not bypass the causal fallback.

## Monitoring recommendations

A future implementation should monitor:

- sensor baseline and saturation;
- event-detector confidence and channel votes;
- process range relative to the training builds;
- disagreement between causal and PINN predictions;
- high-temperature and long-dwell out-of-domain conditions;
- interval width and calibration drift.
