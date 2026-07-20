# Reference Material

## APDL and FEM provenance

- `WAAM_simulation.lgw`: legacy thermal APDL source used for material-property provenance and Stage 4 audit.
- `fem_legacy/`: uploaded 25-layer and smaller historical simulation material, including mesh/structural images.
- `ansys_export/`: optional export scaffold for future numerical nodal-temperature data.
- `audit/`: machine-readable findings from the FEM/APDL readiness audit.

The historical 25-layer model is not treated as experimental temperature truth because its travel speed, wall width, ambient temperature, cooling schedule and heat-source implementation differ from the final physical builds.

## Build photographs

`build_photos/` contains W1, W2 and W3 photographs used for provenance and repository presentation. Historical “30 mm” annotations are not used as the governing geometry.
