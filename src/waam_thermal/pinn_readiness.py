from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import qmc


REQUIRED_FEM_COLUMNS = {
    "result_set",
    "time_s",
    "node_id",
    "x_raw_m",
    "y_raw_m",
    "z_raw_m",
    "temperature_C",
}


@dataclass(frozen=True)
class Stage4Paths:
    root: Path
    experiment_config: Path
    stage4_config: Path
    events_csv: Path
    apdl_file: Path
    fem_csv: Path
    output_dir: Path


def default_paths(root: str | Path) -> Stage4Paths:
    root_path = Path(root).resolve()
    return Stage4Paths(
        root=root_path,
        experiment_config=root_path / "configs" / "experiment.json",
        stage4_config=root_path / "configs" / "pinn_stage4.json",
        events_csv=root_path / "results" / "stage1_final" / "Accepted_Thermal_Layer_Events.csv",
        apdl_file=root_path / "references" / "WAAM_simulation.lgw",
        fem_csv=root_path / "data" / "fem" / "FEM_Nodal_Temperature.csv",
        output_dir=root_path / "results" / "stage4_0",
    )


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def build_geometry_manifest(experiment: dict[str, Any], stage4: dict[str, Any]) -> dict[str, Any]:
    exp = experiment["experiment"]
    substrate = exp["substrate"]
    wall = exp["wall"]
    sensors = stage4["sensors_mm"]

    errors: list[str] = []
    warnings: list[str] = []
    if substrate["length_mm"] != wall["deposition_length_mm"]:
        errors.append("Wall and substrate lengths are not equal.")
    if not math.isclose(float(exp["sensor_depth_mm"]), 5.0, abs_tol=1e-9):
        errors.append("Sensor depth must be 5 mm below the top surface.")
    for name, xyz in sensors.items():
        x, y, z = map(float, xyz)
        if not (0.0 <= x <= float(substrate["length_mm"])):
            errors.append(f"{name} x-coordinate is outside the substrate.")
        if not (-float(substrate["width_mm"]) / 2 <= y <= float(substrate["width_mm"]) / 2):
            errors.append(f"{name} y-coordinate is outside the substrate.")
        if not (-float(substrate["thickness_mm"]) <= z <= 0.0):
            errors.append(f"{name} z-coordinate is outside the substrate thickness.")
    if wall["nominal_width_mm"] > substrate["width_mm"]:
        errors.append("Wall width exceeds substrate width.")
    if wall["nominal_layer_height_mm"] * 24 > wall["nominal_height_mm"] * 1.2:
        warnings.append("Layer-height and wall-height values should remain approximate, not exact geometry constraints.")

    return {
        "coordinate_system": stage4["coordinate_system"],
        "geometry_mm": stage4["geometry_mm"],
        "wall": wall,
        "substrate": substrate,
        "sensors_mm": sensors,
        "sensor_mapping_status": exp["sensor_mapping_status"],
        "geometry_status": "valid" if not errors else "invalid",
        "errors": errors,
        "warnings": warnings,
    }


def sensor_coordinate_table(stage4: dict[str, Any]) -> pd.DataFrame:
    rows = []
    for name, (x, y, z) in stage4["sensors_mm"].items():
        rows.append(
            {
                "sensor": name,
                "x_long_mm": float(x),
                "y_trans_mm": float(y),
                "z_vertical_mm": float(z),
                "side": name[0],
                "radial_role": "near" if name.endswith("1") else "far",
                "distance_from_weld_centerline_mm": abs(float(y)),
                "mapping_status": "working assumption supported by recollection and thermal response",
            }
        )
    return pd.DataFrame(rows)


def build_provisional_source_schedule(events: pd.DataFrame, experiment: dict[str, Any]) -> pd.DataFrame:
    samples = experiment["samples"]
    rows: list[dict[str, Any]] = []
    for _, event in events.sort_values(["build_id", "global_event_id"]).iterrows():
        sample = str(event["sample"])
        spec = samples[sample]
        speed = float(spec["travel_speed_mm_s"])
        length = float(experiment["experiment"]["wall"]["deposition_length_mm"])
        duration = length / speed
        passes = int(spec["passes_per_layer"])
        trigger = float(event["trigger_time_s"])
        for pass_index in range(1, passes + 1):
            direction = 1 if pass_index % 2 == 1 else -1
            if passes == 1:
                direction = 1
            start = trigger + (pass_index - 1) * duration
            end = start + duration
            rows.append(
                {
                    "build_id": event["build_id"],
                    "physical_sample": event["physical_sample"],
                    "sequence_id": event["sequence_id"],
                    "source_segment": sample,
                    "global_event_id": int(event["global_event_id"]),
                    "provisional_layer_index": int(event["global_event_id"]),
                    "pass_index_within_layer": pass_index,
                    "passes_per_layer": passes,
                    "direction": "+x" if direction > 0 else "-x",
                    "x_start_mm": 0.0 if direction > 0 else length,
                    "x_end_mm": length if direction > 0 else 0.0,
                    "y_center_mm": 0.0,
                    "travel_speed_mm_s": speed,
                    "estimated_arc_on_s": start,
                    "estimated_arc_off_s": end,
                    "estimated_pass_duration_s": duration,
                    "current_A": float(spec["current_A"]),
                    "voltage_V": float(spec["voltage_V"]),
                    "heat_input_kJ_mm": float(spec["heat_input_kJ_mm"]),
                    "timing_status": "provisional_event_anchored",
                    "timing_caveat": "thermal trigger is not an independently logged arc-on time",
                    "expected_layer_count_approx": int(spec["expected_layer_count_approx"]),
                    "event_count_exceeds_expected": int(event["global_event_id"]) > int(spec["expected_layer_count_approx"]),
                }
            )
    return pd.DataFrame(rows)


def parse_apdl_set_values(text: str) -> dict[str, str]:
    values: dict[str, str] = {}
    pattern = re.compile(r"^\s*\*SET\s*,\s*([^,\s]+)\s*,\s*([^!\r\n]+)", re.IGNORECASE | re.MULTILINE)
    for name, value in pattern.findall(text):
        values[name.strip().lower()] = value.strip().rstrip(",")
    return values


def audit_legacy_apdl(path: Path, experiment: dict[str, Any]) -> dict[str, Any]:
    text = path.read_text(encoding="utf-8", errors="replace")
    sets = parse_apdl_set_values(text)
    findings: list[dict[str, str]] = []

    def add(severity: str, code: str, message: str) -> None:
        findings.append({"severity": severity, "code": code, "message": message})

    if "*SET,v,1.2e-3".lower() in text.lower().replace(" ", ""):
        add("high", "GENERIC_SPEED", "Legacy APDL uses 1.2 mm/s, which does not match 140 A, 180 A, or 220 A successful-build travel speeds.")
    else:
        raw_v = sets.get("v")
        if raw_v:
            add("info", "APDL_SPEED", f"Legacy APDL speed expression: {raw_v}.")

    if re.search(r"\*SET\s*,\s*pt\s*,\s*7E?-?3", text, re.IGNORECASE):
        add("medium", "WALL_HALF_WIDTH", "Legacy APDL sets a 7 mm half print width (14 mm full), while the experimental wall width is approximately 20 mm.")
    if re.search(r"\*SET\s*,\s*nsty\s*,\s*3", text, re.IGNORECASE):
        add("high", "LAYER_COUNT", "Legacy APDL demonstration loop uses nsty=3 and is not a 24–27 layer build schedule.")
    undefined = [name for name in ("T0", "mu", "sigma") if not re.search(rf"\*SET\s*,\s*{name}\s*,", text, re.IGNORECASE)]
    if undefined:
        add("critical", "UNDEFINED_GAUSSIAN_PARAMETERS", "Gaussian expressions reference parameters not defined in the supplied file: " + ", ".join(undefined) + ".")
    if not re.search(r"RDSF|RAD|EMIS", text, re.IGNORECASE):
        add("medium", "NO_RADIATION", "No explicit radiation/emissivity boundary command was found in the supplied APDL file.")
    if re.search(r"SF\s*,\s*ALL\s*,\s*CONV\s*,\s*600", text, re.IGNORECASE):
        add("info", "BASE_EFFECTIVE_HTC", "A 600 W/m²K effective bottom convection/contact coefficient is present.")
    if re.search(r"SF\s*,\s*ALL\s*,\s*CONV\s*,\s*15\s*,\s*25", text, re.IGNORECASE):
        add("medium", "AMBIENT_MISMATCH", "Legacy APDL applies 25 °C ambient in convection commands; audited experiment configuration uses 30 °C.")
    if "RECTNG,0,0.007,0,0.05".lower() in text.lower().replace(" ", ""):
        add("info", "HALF_MODEL", "The wall is created from raw X=0 to 7 mm on a transverse half-domain; full D/U symmetry requires mirroring or a full-width model.")
    if not re.search(r"\*VWRITE.*TEMP|FEM_Nodal_Temperature", text, re.IGNORECASE):
        add("high", "NO_SPATIAL_EXPORT", "The supplied APDL does not export a tidy nodal x-y-z-time-temperature table required for PINN supervision.")

    return {
        "source_file": str(path),
        "parsed_set_values": sets,
        "canonical_mapping": experiment["stage4"]["legacy_apdl_coordinate_mapping"],
        "findings": findings,
        "status": "requires_revision_before_pinn_fem_generation",
    }


def canonicalize_fem_export(raw: pd.DataFrame) -> pd.DataFrame:
    missing = REQUIRED_FEM_COLUMNS.difference(raw.columns)
    if missing:
        raise ValueError(f"FEM export is missing columns: {sorted(missing)}")
    out = raw.copy()
    out["x_long_mm"] = 1000.0 * pd.to_numeric(out["z_raw_m"], errors="coerce")
    out["y_trans_mm_half"] = 1000.0 * pd.to_numeric(out["x_raw_m"], errors="coerce")
    out["z_vertical_mm"] = 1000.0 * pd.to_numeric(out["y_raw_m"], errors="coerce")
    out["temperature_C"] = pd.to_numeric(out["temperature_C"], errors="coerce")
    return out


def validate_fem_export(path: Path, stage4: dict[str, Any]) -> dict[str, Any]:
    if not path.exists():
        return {
            "status": "missing",
            "path": str(path),
            "message": "Run the supplied ANSYS export macro and place the CSV at this path.",
        }
    raw = pd.read_csv(path)
    missing = sorted(REQUIRED_FEM_COLUMNS.difference(raw.columns))
    if missing:
        return {"status": "invalid_schema", "path": str(path), "missing_columns": missing}
    clean = canonicalize_fem_export(raw)
    finite = clean[["time_s", "x_long_mm", "y_trans_mm_half", "z_vertical_mm", "temperature_C"]].replace([np.inf, -np.inf], np.nan).dropna()
    unique_times = int(finite["time_s"].nunique())
    unique_nodes = int(finite["node_id"].nunique())
    cfg = stage4["fem_export"]
    errors: list[str] = []
    if unique_times < int(cfg["minimum_unique_times"]):
        errors.append("Too few unique result times.")
    if unique_nodes < int(cfg["minimum_unique_nodes"]):
        errors.append("Too few unique nodes.")
    if finite.empty:
        errors.append("No finite FEM rows remain after numeric validation.")
    return {
        "status": "valid" if not errors else "invalid_content",
        "path": str(path),
        "rows": int(len(raw)),
        "finite_rows": int(len(finite)),
        "unique_times": unique_times,
        "unique_nodes": unique_nodes,
        "time_range_s": [float(finite["time_s"].min()), float(finite["time_s"].max())] if not finite.empty else None,
        "temperature_range_C": [float(finite["temperature_C"].min()), float(finite["temperature_C"].max())] if not finite.empty else None,
        "errors": errors,
    }


def make_collocation_scaffold(stage4: dict[str, Any]) -> pd.DataFrame:
    design = stage4["collocation_design"]
    seed = int(design["seed"])
    rows: list[pd.DataFrame] = []

    def lhs_box(label: str, n: int, bounds: dict[str, float], seed_offset: int) -> None:
        sampler = qmc.LatinHypercube(d=3, seed=seed + seed_offset)
        unit = sampler.random(n=n)
        lo = np.array([bounds["x_min"], bounds["y_min"], bounds["z_min"]], dtype=float)
        hi = np.array([bounds["x_max"], bounds["y_max"], bounds["z_max"]], dtype=float)
        pts = qmc.scale(unit, lo, hi)
        frame = pd.DataFrame(pts, columns=["x_long_mm", "y_trans_mm", "z_vertical_mm"])
        frame.insert(0, "point_type", label)
        frame["time_policy"] = "sample after FEM time grid is available"
        rows.append(frame)

    lhs_box("substrate_interior", int(design["substrate_interior_points"]), stage4["geometry_mm"]["substrate"], 0)
    lhs_box("wall_envelope_candidate", int(design["wall_envelope_points"]), stage4["geometry_mm"]["wall_envelope"], 1)

    sensors = sensor_coordinate_table(stage4)
    probe = sensors.rename(columns={"sensor": "point_label"})[["point_label", "x_long_mm", "y_trans_mm", "z_vertical_mm"]]
    probe.insert(0, "point_type", "thermocouple_probe")
    probe["time_policy"] = "use measured logger timestamps and aligned FEM result times"
    rows.append(probe)
    return pd.concat(rows, ignore_index=True, sort=False)


def write_readiness_report(
    output_path: Path,
    geometry: dict[str, Any],
    apdl_audit: dict[str, Any],
    fem_validation: dict[str, Any],
    source_schedule: pd.DataFrame,
) -> None:
    critical = [f for f in apdl_audit["findings"] if f["severity"] == "critical"]
    high = [f for f in apdl_audit["findings"] if f["severity"] == "high"]
    status = "READY_FOR_FEM_EXPORT_NOT_PINN_TRAINING"
    if geometry["geometry_status"] != "valid":
        status = "BLOCKED_BY_GEOMETRY"
    elif fem_validation["status"] == "valid" and not critical:
        status = "READY_FOR_STAGE4_1_PINN_BASELINE"

    lines = [
        "# Stage 4.0 — PINN/FEM readiness report",
        "",
        f"**Readiness status:** `{status}`",
        "",
        "## Locked experimental geometry",
        "",
        "- Canonical axes: x longitudinal, y transverse, z vertical.",
        "- Substrate: 150 × 100 × 10 mm.",
        "- Wall envelope: 150 × 20 × 50 mm, centered at y=0.",
        "- Thermocouples at x=75 mm and z=-5 mm: D1 y=-20, D2 y=-40, U1 y=+20, U2 y=+40 mm.",
        "",
        "## Provisional moving-source schedule",
        "",
        f"- Rows generated: {len(source_schedule)} pass records.",
        "- Timing is anchored to audited thermal triggers and is therefore provisional, not a direct arc-on log.",
        "- W1 uses two opposite-direction pass records per accepted layer cycle; W2/W3 use one +x pass per layer.",
        "",
        "## Legacy APDL audit",
        "",
        f"- Critical findings: {len(critical)}",
        f"- High-severity findings: {len(high)}",
    ]
    for finding in apdl_audit["findings"]:
        lines.append(f"- **{finding['severity'].upper()} — {finding['code']}:** {finding['message']}")
    lines += [
        "",
        "## FEM field status",
        "",
        f"- FEM export validation: `{fem_validation['status']}`",
        f"- Expected path: `{fem_validation.get('relative_path', 'data/fem/FEM_Nodal_Temperature.csv')}`",
        "",
        "## Scientific gate",
        "",
        "A full PINN must not be trained or reported yet. First export the transient nodal temperature field from ANSYS, validate coordinates/units/times, and verify temperatures at the four thermocouple probe coordinates. Stage 4.1 begins only after that gate passes.",
    ]
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_stage4(root: str | Path) -> dict[str, Any]:
    paths = default_paths(root)
    paths.output_dir.mkdir(parents=True, exist_ok=True)
    experiment = load_json(paths.experiment_config)
    stage4 = load_json(paths.stage4_config)
    events = pd.read_csv(paths.events_csv)

    geometry = build_geometry_manifest(experiment, stage4)
    sensors = sensor_coordinate_table(stage4)
    source_schedule = build_provisional_source_schedule(events, experiment)
    apdl_audit = audit_legacy_apdl(paths.apdl_file, experiment)
    fem_validation = validate_fem_export(paths.fem_csv, stage4)
    fem_validation['relative_path'] = 'data/fem/FEM_Nodal_Temperature.csv'
    collocation = make_collocation_scaffold(stage4)

    (paths.output_dir / "PINN_Geometry_Manifest.json").write_text(json.dumps(geometry, indent=2), encoding="utf-8")
    sensors.to_csv(paths.output_dir / "Thermocouple_Coordinates.csv", index=False)
    source_schedule.to_csv(paths.output_dir / "Provisional_Heat_Source_Schedule.csv", index=False)
    (paths.output_dir / "Legacy_APDL_Audit.json").write_text(json.dumps(apdl_audit, indent=2), encoding="utf-8")
    (paths.output_dir / "FEM_Export_Validation.json").write_text(json.dumps(fem_validation, indent=2), encoding="utf-8")
    collocation.to_csv(paths.output_dir / "PINN_Collocation_Scaffold.csv", index=False)
    write_readiness_report(paths.output_dir / "Stage4_0_Readiness_Report.md", geometry, apdl_audit, fem_validation, source_schedule)

    summary = {
        "stage": "4.0",
        "geometry_status": geometry["geometry_status"],
        "thermocouple_count": int(len(sensors)),
        "accepted_layer_events": int(len(events)),
        "provisional_pass_rows": int(len(source_schedule)),
        "collocation_scaffold_rows": int(len(collocation)),
        "legacy_apdl_status": apdl_audit["status"],
        "fem_export_status": fem_validation["status"],
        "pinn_training_status": "blocked_pending_validated_spatial_fem_field" if fem_validation["status"] != "valid" else "ready_for_stage4_1_baseline",
    }
    (paths.output_dir / "Stage4_0_Summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
