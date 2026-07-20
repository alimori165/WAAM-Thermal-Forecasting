# Research Roadmap

The planned pipeline through Stage 4.6 is complete. Future work is intentionally separated from the locked results.

## Highest-priority validation

- collect at least ten independent successful builds across the process range;
- repeat each process condition to separate condition effects from wall-to-wall variability;
- add external-build validation without model re-selection;
- document thermocouple calibration and exact logger synchronisation.

## Spatial thermal validation

- export numerical nodal temperatures from a calibrated FEM model;
- add independent infrared thermography or embedded spatial sensors;
- validate PINN contours away from the four existing thermocouples;
- test full 3D moving-source and layer-activation models.

## Physics and process scope

- temperature-dependent latent heat and phase-change representation;
- calibrated heat-source geometry and arc efficiency;
- contact conductance and fixture effects;
- wall-height and bead-geometry feedback;
- connection to microstructure, residual stress and distortion.

## Reliability and deployment research

- sharper externally calibrated prediction intervals;
- explicit out-of-domain detection;
- real-time event detection latency measurement;
- sensor-failure and disagreement alarms;
- controller-in-the-loop tests with hard causal fallback and safety interlocks.
