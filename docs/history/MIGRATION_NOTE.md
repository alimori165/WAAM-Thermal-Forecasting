# Migration from the earlier Stage 3 folder

The safest option is to use this project as a new folder rather than overwriting
the earlier `WAAM_PINN_Stage1` folder. The earlier folder contains obsolete raw-file
assignments and pre-audit results.

Recommended:

1. Keep the old folder as an archive.
2. Extract `WAAM_Thermal_Final` beside it.
3. Create/activate a virtual environment.
4. Run `python scripts/run_all.py` and `pytest -q`.

The old Stage 3 results must not be mixed with the corrected `stage1_final`,
`stage2_final`, `stage3_final`, and `final_validation` folders.
