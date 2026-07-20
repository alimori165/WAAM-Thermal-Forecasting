# Stage 4.2 — first sensor-constrained inverse PINN baseline

## Scope

This is a real PINN baseline trained on the audited W2 180 A thermocouple histories.
Automatic differentiation enforces the transient heat equation inside the ST37 substrate cross-section,
with a Gaussian heat-flux boundary, convection, radiation, and APDL-derived thermal-property priors.
It is not presented as a validated full three-dimensional field because only four spatial points are experimentally observed.

## Validation

- Entire held-out events: [5, 10, 15, 20]
- Training rows: 15408
- Held-out rows: 3056
- Data-only held-out MAE: 16.525 °C
- PINN held-out MAE: 16.124 °C
- PINN MAE change versus data-only network: 2.43%

## Fitted effective parameters

- Effective diffusivity: 1.455707e-05 m²/s
- APDL prior diffusivity at 200 °C: 1.470708e-05 m²/s
- Effective convection coefficient: 16.756 W/m²K
- Effective arc efficiency: 0.606

## Scientific interpretation

The reconstructed temperature field is physics-constrained but experimentally anchored only at D1, D2, U1, and U2.
Contours between and beyond those sensors are model reconstructions, not direct measurements or numerical-FEM validation.
Stage 4.3 should extend this model across W1/W2/W3 and perform leave-one-build-out validation.