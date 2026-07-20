# Migration to Stage 4.4

Extract the Stage 4.4 patch into the existing project and replace matching files. Then run:

```powershell
pip install -e .
python scripts/run_stage4_4.py
pytest -q
```

Stage 4.4 reads the Stage 4.3 checkpoints from `results/stage4_3_multibuild_pinn` and writes new outputs to `results/stage4_4_fewshot_pinn`.
