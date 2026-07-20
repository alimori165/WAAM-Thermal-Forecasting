# Limitations and Claim Boundaries

## Independent sample size

Although the repository contains thousands of time rows and 76 thermal cycles, only three successful physical builds are independent experiments. Confidence intervals and generalisation claims must respect this cluster structure.

## Spatial identifiability

Four thermocouple traces at one longitudinal station do not uniquely identify a complete temperature field, moving heat-source geometry, contact conductance, emissivity and convection simultaneously.

The PINN temperature contours are physics-constrained reconstructions, not independently validated spatial measurements.

## FEM provenance

The available 25-layer APDL model is valuable as geometry and material-property provenance, but it differs from the final experiments in travel speed, wall width, ambient temperature, cooling schedule and heat-source implementation. No numerical nodal temperature field from that simulation was used as training truth.

## Build heterogeneity

- W1 uses two overlapping opposite-direction passes per layer.
- W2 and W3 use one deposition pass per layer.
- W3 includes sensor reconnection and time-varying channel masks.

A model trained on two builds may therefore be interpolating or extrapolating in process strategy, not merely predicting a new sample from the same distribution.

## Forecast target

The primary target is the next thermal-cycle consensus peak at the instrumented substrate location. It is not melt-pool temperature, bead temperature, wall-top temperature or complete cooling-curve prediction.

## Schedule-aware results

Models using the true next event interval are not strictly causal unless that schedule is available before prediction. They are reported separately from deployable next-event forecasting.

## Uncertainty

The Stage 4.5 intervals are exploratory. Coverage exceeds the nominal level but interval width is too large for process control. Calibration was not tested on an external build set.

## Statistical evidence

The gated hybrid shows a small pooled improvement, but the build/event hierarchical-bootstrap interval includes zero. The repository therefore does not claim statistically conclusive superiority over the causal fallback.

## Deployment

No latency, hardware integration, cybersecurity, fail-safe control or production-line validation has been performed. This is a research prototype.
