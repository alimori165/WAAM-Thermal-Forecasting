# Migration to Stage 4.6

Extract the Stage 4.6 patch over the Stage 4.5 project and replace existing files.

Run:

```powershell
pip install -e .
python scripts/run_stage4_6.py
pytest -q
```

If `Hybrid_Future_Test_Predictions.csv.gz` is absent, the Stage 4.6 runner regenerates Stage 4.5 automatically before the final synthesis.

Expected test result: `50 passed`.
