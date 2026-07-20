# Stage 4.2 sensor-constrained inverse PINN

Stage 4.2 is the first actual physics-informed neural network in the project. It begins with the clean W2 180 A wall because that build has one uninterrupted logger sequence and four usable thermocouples.

## Domain and data

The model reconstructs the substrate mid-length cross-section:

- transverse coordinate: `-50 <= y <= +50 mm`
- depth coordinate: `-10 <= z <= 0 mm`
- sensor depth: `z = -5 mm`
- D1/U1: `|y| = 20 mm`
- D2/U2: `|y| = 40 mm`

Training data are sampled within each audited thermal-layer event. Entire events 5, 10, 15, and 20 are withheld from all four sensor histories.

## Physics

The interior residual is the transient heat equation in the substrate cross-section. The top surface uses a Gaussian heat-flux boundary, convection, and radiation. The bottom surface uses an effective convective/contact boundary. Effective diffusivity, convection, and source efficiency are inverse parameters constrained around APDL-derived priors.

## Limits

The field is experimentally observed at only four points. Temperatures between and beyond these points are physics-constrained reconstructions, not direct measurements and not FEM-validated spatial truth. The model does not claim a validated full three-dimensional field.
