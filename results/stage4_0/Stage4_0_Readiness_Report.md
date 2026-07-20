# Stage 4.0 — PINN/FEM readiness report

**Readiness status:** `READY_FOR_FEM_EXPORT_NOT_PINN_TRAINING`

## Locked experimental geometry

- Canonical axes: x longitudinal, y transverse, z vertical.
- Substrate: 150 × 100 × 10 mm.
- Wall envelope: 150 × 20 × 50 mm, centered at y=0.
- Thermocouples at x=75 mm and z=-5 mm: D1 y=-20, D2 y=-40, U1 y=+20, U2 y=+40 mm.

## Provisional moving-source schedule

- Rows generated: 104 pass records.
- Timing is anchored to audited thermal triggers and is therefore provisional, not a direct arc-on log.
- W1 uses two opposite-direction pass records per accepted layer cycle; W2/W3 use one +x pass per layer.

## Legacy APDL audit

- Critical findings: 1
- High-severity findings: 3
- **HIGH — GENERIC_SPEED:** Legacy APDL uses 1.2 mm/s, which does not match 140 A, 180 A, or 220 A successful-build travel speeds.
- **MEDIUM — WALL_HALF_WIDTH:** Legacy APDL sets a 7 mm half print width (14 mm full), while the experimental wall width is approximately 20 mm.
- **HIGH — LAYER_COUNT:** Legacy APDL demonstration loop uses nsty=3 and is not a 24–27 layer build schedule.
- **CRITICAL — UNDEFINED_GAUSSIAN_PARAMETERS:** Gaussian expressions reference parameters not defined in the supplied file: T0, mu, sigma.
- **MEDIUM — NO_RADIATION:** No explicit radiation/emissivity boundary command was found in the supplied APDL file.
- **INFO — BASE_EFFECTIVE_HTC:** A 600 W/m²K effective bottom convection/contact coefficient is present.
- **MEDIUM — AMBIENT_MISMATCH:** Legacy APDL applies 25 °C ambient in convection commands; audited experiment configuration uses 30 °C.
- **INFO — HALF_MODEL:** The wall is created from raw X=0 to 7 mm on a transverse half-domain; full D/U symmetry requires mirroring or a full-width model.
- **HIGH — NO_SPATIAL_EXPORT:** The supplied APDL does not export a tidy nodal x-y-z-time-temperature table required for PINN supervision.

## FEM field status

- FEM export validation: `missing`
- Expected path: `data/fem/FEM_Nodal_Temperature.csv`

## Scientific gate

A full PINN must not be trained or reported yet. First export the transient nodal temperature field from ANSYS, validate coordinates/units/times, and verify temperatures at the four thermocouple probe coordinates. Stage 4.1 begins only after that gate passes.
