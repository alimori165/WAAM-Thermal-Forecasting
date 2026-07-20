# Migration to Stage 4.2

Extract `WAAM_PINN_Stage4_2_patch.zip` into the existing project root and replace files when prompted.

Then run:

```powershell
.venv\Scripts\Activate.ps1
pip install -e .
python scripts/run_stage4_2.py
pytest -q
```

Expected test result: `31 passed`.

The default Stage 4.2 run trains a data-only event network for 600 epochs, then initializes the PINN from that solution and applies 100 physics-informed fine-tuning epochs. On CPU the reference run took approximately half a minute, but runtime depends on hardware and PyTorch installation.
