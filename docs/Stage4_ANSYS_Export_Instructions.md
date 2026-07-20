# Stage 4.0 — ANSYS export instructions

## Purpose

Export a spatial transient temperature table for PINN supervision and validation. The output must contain one row per node per result time.

## Before running

1. Open the **successful-build thermal model**, not the structural result file.
2. Confirm the complete thermal analysis has been solved and the `.RTH` result file is available.
3. Keep the original model and results backed up.
4. The supplied legacy APDL is a half-width demonstration model and is not yet a faithful W1/W2/W3 build definition.

## Run the macro

Copy `references/ansys_export/WAAM_Stage4_FEM_Export.mac` into the ANSYS working directory and run it in POST1 after loading the thermal result file.

The macro should produce:

```text
FEM_Nodal_Temperature.csv
```

Copy that file into:

```text
data/fem/FEM_Nodal_Temperature.csv
```

Then run:

```powershell
python scripts/run_stage4.py
pytest -q
```

## Required columns

```text
result_set,time_s,node_id,x_raw_m,y_raw_m,z_raw_m,temperature_C
```

## Coordinate mapping for the supplied legacy APDL

The supplied APDL appears to use:

- raw ANSYS `Z` as longitudinal deposition direction;
- raw ANSYS `X` as one-sided transverse distance from the symmetry plane;
- raw ANSYS `Y` as the vertical coordinate.

The Python Stage 4 validator therefore uses:

```text
x_long_mm = 1000 × z_raw_m
y_trans_mm_half = 1000 × x_raw_m
z_vertical_mm = 1000 × y_raw_m
```

Do not mirror the field or train a PINN until the exported coordinate ranges are inspected and verified.
