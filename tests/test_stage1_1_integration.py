import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_reference_recordings_produce_reviewed_event_counts(tmp_path):
    output_dir = tmp_path / "stage1_final"
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "run_stage1.py"),
            "--output-dir",
            str(output_dir),
        ],
        check=True,
        cwd=ROOT,
    )
    summary = json.loads((output_dir / "Stage1_Final_Summary.json").read_text())
    assert summary["W1_140A_S0"]["detected_events"] == 1
    assert summary["W1_140A_S1"]["detected_events"] == 27
    assert summary["W2_180A_S0"]["detected_events"] == 24
    assert summary["W3_220A_S0"]["detected_events"] == 7
    assert summary["W3_220A_S1"]["detected_events"] == 17
