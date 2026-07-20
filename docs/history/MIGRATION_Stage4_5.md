# Migration to Stage 4.5

Extract the Stage 4.5 patch into the existing project and replace matching files.

```powershell
pip install -e .
python scripts/run_stage4_5.py
pytest -q
```

Expected test count after installation: `44 passed`.

Stage 4.5 does not overwrite Stage 4.4 results. New outputs are written to:

`results\stage4_5_hybrid_gate`
