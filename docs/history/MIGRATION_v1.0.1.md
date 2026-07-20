# Migration to v1.0.1

This release does not change the 71-row audited modelling dataset or the primary fitted model. It locks the scientific reporting and adds reproducible diagnostics.

## Apply over v1.0.0

1. Back up or rename the existing `results/final_validation` folder if you want to preserve the previous report.
2. Extract the v1.0.1 patch into the project root and replace matching files.
3. In the active virtual environment run:

```powershell
pip install -e .
python scripts/run_all.py
pytest -q
```

Expected test result: `20 passed`.

## New outputs

- `Primary_Model_Build_Comparison.csv`
- `Primary_Model_MAE_By_Build.png`
- `Single_Sensor_Event_Audit.csv`
- `Single_Sensor_Event_Sensitivity.csv`
- `Single_Sensor_Event_Sensitivity.png`
- `Primary_Model_Temperature_Band_Diagnostics.csv`
- `Primary_Model_Sequence_Metrics.csv`
- `Top_Absolute_Error_Cases.csv`

The primary pooled metrics remain MAE 19.23 °C, RMSE 26.24 °C and R² 0.736.
