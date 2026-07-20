from __future__ import annotations

from pathlib import Path

from waam_thermal.fem_legacy_audit import audit_25layer_apdl, audit_image_archive, audit_small_apdl

ROOT = Path(__file__).resolve().parents[1]
REF = ROOT / "references" / "fem_legacy"


def test_25layer_apdl_is_real_25_layer_prior_but_not_numeric_field():
    audit = audit_25layer_apdl(REF / "25layers.lgw")
    assert audit["parsed"]["layer_count"] == 25
    assert audit["parsed"]["deposition_length_mm"] == 150.0
    assert audit["parsed"]["wall_height_mm"] == 50.0
    assert audit["numeric_temperature_field_available"] is False
    assert audit["scientific_status"] == "usable_as_APDL_prior_with_corrections"
    codes = {x["code"] for x in audit["findings"]}
    assert "3D_ELEMENT_BIRTH" in codes
    assert "NO_NUMERIC_FIELD_EXPORT" in codes
    assert "SPEED_MISMATCH" in codes


def test_small_final_lgw_is_not_the_25_layer_model():
    audit = audit_small_apdl(REF / "final.lgw")
    assert audit["parsed"]["declared_nst"] == 5
    assert audit["parsed"]["nsty"] == 3
    assert audit["scientific_status"].startswith("usable_only")


def test_uploaded_archive_has_no_thermal_field_supervision():
    table = audit_image_archive(REF / "images")
    assert len(table) == 17
    assert not table["usable_for_thermal_pinn_supervision"].any()
    assert set(table["category"]).issubset({"mesh", "displacement", "stress", "unknown"})
