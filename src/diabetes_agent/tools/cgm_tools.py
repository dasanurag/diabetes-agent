"""CGM analysis tools — called by the Data Agent."""

from __future__ import annotations
from typing import Optional
from ..data_loader import (
    find_patient_file, load_patient_cgm, compute_cgm_metrics, load_clinical_summary
)
from ..models import CGMMetrics, ClinicalSummary


def tool_load_and_compute_metrics(patient_id: str) -> dict:
    """
    Load CGM data for a patient and compute all clinical metrics.

    Args:
        patient_id: Patient identifier, e.g. '1001_0_20210730' or just '1001'.

    Returns:
        Dict with 'metrics' (CGMMetrics) and 'clinical' (ClinicalSummary) or 'error'.
    """
    result = find_patient_file(patient_id)
    if result is None:
        return {"error": f"Patient '{patient_id}' not found. Use list_patients() to see available IDs."}

    file_path, diabetes_type = result
    actual_pid = file_path.split("/")[-1].replace(".xlsx", "").replace(".xls", "")

    try:
        readings = load_patient_cgm(file_path)
        metrics = compute_cgm_metrics(actual_pid, readings)
        clinical = load_clinical_summary(actual_pid, diabetes_type)
        return {
            "patient_id": actual_pid,
            "diabetes_type": diabetes_type,
            "metrics": metrics.model_dump(),
            "clinical": clinical.model_dump() if clinical else None,
        }
    except Exception as e:
        return {"error": str(e)}


def tool_get_cgm_timeseries(patient_id: str, max_points: int = 100) -> dict:
    """
    Return raw CGM readings for a patient (sampled to max_points for context efficiency).

    Args:
        patient_id: Patient identifier.
        max_points: Max number of readings to return (default 100 to manage context size).
    """
    result = find_patient_file(patient_id)
    if result is None:
        return {"error": f"Patient '{patient_id}' not found."}

    file_path, diabetes_type = result
    readings = load_patient_cgm(file_path)

    # Sample evenly
    step = max(1, len(readings) // max_points)
    sampled = readings[::step][:max_points]

    return {
        "patient_id": patient_id,
        "total_readings": len(readings),
        "returned_readings": len(sampled),
        "readings": [
            {
                "timestamp": r.timestamp.isoformat(),
                "cgm_mgdl": r.cgm_mgdl,
                "cbg_mgdl": r.cbg_mgdl,
                "dietary_intake": r.dietary_intake,
                "insulin_sc": r.insulin_sc_units,
            }
            for r in sampled
        ],
    }


def tool_get_insulin_events(patient_id: str) -> dict:
    """
    Summarize all insulin dosing events for a patient.

    Args:
        patient_id: Patient identifier.
    """
    result = find_patient_file(patient_id)
    if result is None:
        return {"error": f"Patient '{patient_id}' not found."}

    file_path, _ = result
    readings = load_patient_cgm(file_path)

    sc_doses = [(r.timestamp.isoformat(), r.insulin_sc_units) for r in readings if r.insulin_sc_units]
    bolus_doses = [(r.timestamp.isoformat(), r.csii_bolus_units) for r in readings if r.csii_bolus_units]
    basal_rates = [(r.timestamp.isoformat(), r.csii_basal_rate) for r in readings if r.csii_basal_rate]
    iv_doses = [(r.timestamp.isoformat(), r.insulin_iv_units) for r in readings if r.insulin_iv_units]

    return {
        "patient_id": patient_id,
        "sc_injections": {"count": len(sc_doses), "events": sc_doses[:20]},
        "csii_bolus": {"count": len(bolus_doses), "events": bolus_doses[:20]},
        "csii_basal": {"count": len(basal_rates), "total_hours": len(basal_rates) * 0.25},
        "iv_insulin": {"count": len(iv_doses), "events": iv_doses[:10]},
    }
