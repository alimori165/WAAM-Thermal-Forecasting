# Migration to Stage 4.3

Copy the Stage 4.3 patch into the existing project and replace matching files.

Then run:

```powershell
pip install -e .
python scripts/run_stage4_3.py
pytest -q
```

Expected test result: `35 passed`.

Stage 4.3 does not overwrite Stage 4.2 results. It creates a new folder:

`results/stage4_3_multibuild_pinn`
