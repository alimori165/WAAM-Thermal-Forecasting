from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

import pandas as pd


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


def _first_float(pattern: str, text: str) -> float | None:
    match = re.search(pattern, text, flags=re.IGNORECASE | re.MULTILINE)
    if not match:
        return None
    try:
        return float(match.group(1))
    except ValueError:
        return None


def _has(pattern: str, text: str) -> bool:
    return re.search(pattern, text, flags=re.IGNORECASE | re.MULTILINE) is not None


def audit_25layer_apdl(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    text = _read(path)
    compact = re.sub(r"\s+", "", text).lower()

    speed_m_s = _first_float(r"\*SET\s*,\s*v\s*,\s*([0-9.eE+-]+)", text)
    layers = _first_float(r"\*SET\s*,\s*nsty\s*,\s*([0-9.eE+-]+)", text)
    length_m = _first_float(r"\*set\s*,\s*pl\s*,\s*([0-9.eE+-]+)", text)
    wall_height_m = _first_float(r"\*SET\s*,\s*ph\s*,\s*([0-9.eE+-]+)", text)
    half_wall_width_m = _first_float(r"\*SET\s*,\s*pt\s*,\s*([0-9.eE+-]+)", text)
    activation_temp_c = _first_float(r"D\s*,\s*all\s*,\s*,\s*([0-9.eE+-]+)\s*,[^\n]*TEMP", text)

    surface_h = _first_float(r"SF\s*,\s*ALL\s*,\s*CONV\s*,\s*([0-9.eE+-]+)\s*,\s*25", text)
    base_h = 600.0 if "sf,all,conv,600,25" in compact else None

    nstz = _first_float(r"\*SET\s*,\s*nstz\s*,\s*([0-9.eE+-]+)", text)
    divisor = _first_float(r"\*SET\s*,\s*t\s*,\s*tr\s*/\s*([0-9.eE+-]+)", text)
    pass_duration_s = None
    row_dt_s = None
    approximate_layer_period_s = None
    if speed_m_s and length_m and speed_m_s > 0:
        pass_duration_s = length_m / speed_m_s
    if pass_duration_s and divisor:
        row_dt_s = pass_duration_s / divisor
    if row_dt_s and nstz:
        approximate_layer_period_s = 2.0 * nstz * row_dt_s

    findings: list[dict[str, str]] = []
    def add(severity: str, code: str, message: str) -> None:
        findings.append({"severity": severity, "code": code, "message": message})

    if layers == 25:
        add("positive", "TRUE_25_LAYER_LOOP", "The thermal activation loop explicitly uses nsty=25.")
    else:
        add("high", "LAYER_COUNT_NOT_25", f"Parsed nsty={layers!r}, not 25.")
    if _has(r"ET\s*,\s*2\s*,\s*SOLID278", text) and _has(r"EKILL\s*,\s*ALL", text) and _has(r"EALIVE\s*,\s*all", text):
        add("positive", "3D_ELEMENT_BIRTH", "The model uses SOLID278 with element death/birth for deposition.")
    if activation_temp_c:
        add("high", "IMPOSED_ACTIVATION_TEMPERATURE", f"Deposited elements are activated using a prescribed {activation_temp_c:.0f} °C nodal temperature, not a calibrated moving heat flux.")
    if speed_m_s:
        add("high", "SPEED_MISMATCH", f"The model speed is {1000*speed_m_s:.3f} mm/s; successful experiments used about 1.717, 2.100, and 3.400 mm/s.")
    if half_wall_width_m:
        add("medium", "WALL_WIDTH_MISMATCH", f"The half-wall width is {1000*half_wall_width_m:.1f} mm ({2000*half_wall_width_m:.1f} mm full), versus approximately 20 mm experimentally.")
    if "sf,all,conv,15,25" in compact:
        add("medium", "AMBIENT_25C", "Free-surface convection uses 25 °C ambient; the audited experiment used approximately 30 °C.")
    if base_h:
        add("info", "BASE_EFFECTIVE_COEFFICIENT", "The bottom boundary uses an effective 600 W/m²K coefficient.")
    if not _has(r"RDSF|EMIS|RAD", text):
        add("medium", "NO_EXPLICIT_RADIATION", "No explicit radiation/emissivity boundary command was found.")
    if approximate_layer_period_s:
        add("high", "CONSTANT_SHORT_INTERPASS", f"The scripted layer period is approximately {approximate_layer_period_s:.1f} s, implying about {approximate_layer_period_s-pass_duration_s:.1f} s cooling after a pass; the experiment used roughly 60–900 s variable cooling.")
    if not _has(r"\*VWRITE[^\n]*(TEMP|temperature)|FEM_Nodal_Temperature", text):
        add("high", "NO_NUMERIC_FIELD_EXPORT", "No tidy nodal x-y-z-time-temperature export is written by this log file.")
    if _has(r"LDREAD\s*,\s*TEMP", text):
        add("info", "THERMAL_TO_STRUCTURAL_COUPLING", "The second analysis reads transient temperatures into a structural model using LDREAD.")

    usable_as = [
        "3D geometry and mesh-layout prior",
        "temperature-dependent thermal-property prior",
        "25-layer activation-order prior",
        "initialization/pretraining prior after parameter correction",
    ]
    not_usable_as = [
        "validated experimental FEM field",
        "direct temperature supervision without an RTH/RST/CSV field file",
        "exact digital twin of W1/W2/W3 without correcting speed, wall width, ambient, source model, and interpass schedule",
    ]

    return {
        "source_file": str(path),
        "model_classification": "25-layer 3D transient thermal model followed by sequential structural analysis",
        "parsed": {
            "layer_count": int(layers) if layers is not None else None,
            "deposition_length_mm": 1000 * length_m if length_m else None,
            "wall_height_mm": 1000 * wall_height_m if wall_height_m else None,
            "full_wall_width_mm": 2000 * half_wall_width_m if half_wall_width_m else None,
            "travel_speed_mm_s": 1000 * speed_m_s if speed_m_s else None,
            "pass_duration_s": pass_duration_s,
            "row_time_step_s": row_dt_s,
            "approximate_layer_period_s": approximate_layer_period_s,
            "activation_temperature_C": activation_temp_c,
            "surface_convection_W_m2K": surface_h,
            "base_effective_coefficient_W_m2K": base_h,
            "half_symmetry_model": "rectng,0,0.007,0,0.05" in compact,
        },
        "findings": findings,
        "usable_as": usable_as,
        "not_usable_as": not_usable_as,
        "numeric_temperature_field_available": False,
        "scientific_status": "usable_as_APDL_prior_with_corrections",
    }


def audit_small_apdl(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    text = _read(path)
    loops = {
        "nstx": _first_float(r"\*SET\s*,\s*nstx\s*,\s*([0-9.eE+-]+)", text),
        "nsty": _first_float(r"\*SET\s*,\s*nsty\s*,\s*([0-9.eE+-]+)", text),
        "nstz": _first_float(r"\*SET\s*,\s*nstz\s*,\s*([0-9.eE+-]+)", text),
        "declared_nst": _first_float(r"\*SET\s*,\s*nst\s*,\s*([0-9.eE+-]+)", text),
    }
    fixed_temp = _first_float(r"D\s*,\s*all\s*,\s*,\s*([0-9.eE+-]+)\s*,[^\n]*TEMP", text)
    return {
        "source_file": str(path),
        "model_classification": "small legacy element-activation demonstration / reduced build",
        "parsed": {**loops, "fixed_activation_temperature_C": fixed_temp},
        "scientific_status": "usable_only_for_code_provenance_and_small-model_smoke_tests",
        "numeric_temperature_field_available": False,
        "warning": "The declared nst=5 is not the active deposition loop; the active loop dimensions are nstx/nsty/nstz and do not represent the audited 25-layer build.",
    }


def audit_image_archive(images_dir: str | Path) -> pd.DataFrame:
    images_dir = Path(images_dir)
    rows: list[dict[str, Any]] = []
    for path in sorted(p for p in images_dir.iterdir() if p.is_file()):
        name = path.name
        lower = name.lower()
        category = "mesh" if "untitled" in lower else "displacement" if "dic" in lower else "stress" if "stress" in lower else "unknown"
        rows.append({
            "file": name,
            "category": category,
            "usable_for_thermal_pinn_supervision": False,
            "role": "qualitative structural/mesh provenance" if category in {"mesh", "displacement", "stress"} else "unclassified image",
            "reason": "image-only output has no recoverable nodal x-y-z-time-temperature table",
        })
    return pd.DataFrame(rows)


def run_legacy_fem_readiness(root: str | Path) -> dict[str, Any]:
    root = Path(root).resolve()
    ref = root / "references" / "fem_legacy"
    out = root / "results" / "stage4_1_readiness"
    out.mkdir(parents=True, exist_ok=True)

    audit25 = audit_25layer_apdl(ref / "25layers.lgw")
    audit_small = audit_small_apdl(ref / "final.lgw")
    image_audit = audit_image_archive(ref / "images")

    (out / "APDL_25Layer_Audit.json").write_text(json.dumps(audit25, indent=2), encoding="utf-8")
    (out / "APDL_Small_Model_Audit.json").write_text(json.dumps(audit_small, indent=2), encoding="utf-8")
    image_audit.to_csv(out / "FEM_Image_Archive_Audit.csv", index=False)

    summary = {
        "stage": "4.1-readiness",
        "25layer_apdl_status": audit25["scientific_status"],
        "25layer_count": audit25["parsed"]["layer_count"],
        "numeric_fem_temperature_field_available": False,
        "uploaded_image_count": int(len(image_audit)),
        "uploaded_thermal_field_image_count": 0,
        "recommended_pathway": "sensor_constrained_inverse_pinn_with_APDL_priors",
        "pinn_training_gate": "ready_for_stage4_2_sensor_constrained_baseline",
        "claim_limit": "field reconstruction is physics-constrained but spatially validated only at four thermocouple coordinates",
    }
    (out / "Stage4_1_Readiness_Summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    p = audit25["parsed"]
    lines = [
        "# Stage 4.1 readiness — uploaded FEM/APDL audit",
        "",
        f"**Decision:** `{summary['pinn_training_gate']}`",
        "",
        "## What the 25-layer file actually contains",
        "",
        "- A real 25-layer 3D transient thermal element-birth model, followed by a sequential structural analysis.",
        f"- Parsed wall/build geometry: length {p['deposition_length_mm']:.0f} mm, height {p['wall_height_mm']:.0f} mm, full modeled wall width {p['full_wall_width_mm']:.0f} mm.",
        f"- Parsed speed: {p['travel_speed_mm_s']:.3f} mm/s; fixed activation temperature: {p['activation_temperature_C']:.0f} °C.",
        "- It contains useful temperature-dependent material properties and a 25-layer activation order.",
        "",
        "## Why it is not yet a numerical FEM training dataset",
        "",
        "- No RTH/RST/nodal CSV temperature field was uploaded.",
        "- The image archive contains mesh, displacement, and stress plots only; images cannot supply nodal transient temperature supervision.",
        "- The APDL uses prescribed-temperature element birth rather than a calibrated Gaussian heat flux.",
        "- Speed, wall width, ambient temperature, and interpass schedule differ from the audited experiment.",
        "",
        "## No-ANSYS pathway selected",
        "",
        "We will use the 25-layer APDL as a physics/material/activation prior and train the first inverse PINN directly against the audited thermocouple time histories. The model will be reported as sensor-constrained field reconstruction, not as a FEM-validated full-field digital twin.",
        "",
        "## Optional upgrade without opening ANSYS",
        "",
        "If an existing `.rth`, `.rst`, `.db`, or exported nodal-temperature file is found, it can be added later. No new ANSYS run is required for the sensor-constrained pathway.",
    ]
    (out / "Stage4_1_Uploaded_FEM_Audit_Report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary
