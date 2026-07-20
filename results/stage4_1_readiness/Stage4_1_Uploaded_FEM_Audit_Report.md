# Stage 4.1 readiness — uploaded FEM/APDL audit

**Decision:** `ready_for_stage4_2_sensor_constrained_baseline`

## What the 25-layer file actually contains

- A real 25-layer 3D transient thermal element-birth model, followed by a sequential structural analysis.
- Parsed wall/build geometry: length 150 mm, height 50 mm, full modeled wall width 14 mm.
- Parsed speed: 1.200 mm/s; fixed activation temperature: 1500 °C.
- It contains useful temperature-dependent material properties and a 25-layer activation order.

## Why it is not yet a numerical FEM training dataset

- No RTH/RST/nodal CSV temperature field was uploaded.
- The image archive contains mesh, displacement, and stress plots only; images cannot supply nodal transient temperature supervision.
- The APDL uses prescribed-temperature element birth rather than a calibrated Gaussian heat flux.
- Speed, wall width, ambient temperature, and interpass schedule differ from the audited experiment.

## No-ANSYS pathway selected

We will use the 25-layer APDL as a physics/material/activation prior and train the first inverse PINN directly against the audited thermocouple time histories. The model will be reported as sensor-constrained field reconstruction, not as a FEM-validated full-field digital twin.

## Optional upgrade without opening ANSYS

If an existing `.rth`, `.rst`, `.db`, or exported nodal-temperature file is found, it can be added later. No new ANSYS run is required for the sensor-constrained pathway.
