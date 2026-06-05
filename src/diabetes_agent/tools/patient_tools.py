"""Patient lookup and listing tools."""

from __future__ import annotations
from ..data_loader import list_all_patients, find_patient_file, load_clinical_summary


def tool_list_patients(diabetes_type: str = "all", limit: int = 30) -> dict:
    """
    List available patients in the dataset.

    Args:
        diabetes_type: 'T1DM', 'T2DM', or 'all'.
        limit: Max number of patients to return.
    """
    all_pts = list_all_patients()
    if diabetes_type.upper() in ("T1DM", "T2DM"):
        filtered = {k: v for k, v in all_pts.items() if v["type"] == diabetes_type.upper()}
    else:
        filtered = all_pts

    items = list(filtered.items())[:limit]
    return {
        "total": len(filtered),
        "returned": len(items),
        "patients": [{"patient_id": pid, "type": info["type"]} for pid, info in items],
    }


def tool_get_clinical_summary(patient_id: str) -> dict:
    """
    Get the clinical summary (demographics, labs, complications, medications) for a patient.

    Args:
        patient_id: Patient identifier.
    """
    result = find_patient_file(patient_id)
    if result is None:
        return {"error": f"Patient '{patient_id}' not found."}

    file_path, diabetes_type = result
    actual_pid = file_path.split("/")[-1].replace(".xlsx", "").replace(".xls", "")
    summary = load_clinical_summary(actual_pid, diabetes_type)
    if summary is None:
        return {"error": f"Clinical summary not found for {patient_id}"}
    return summary.model_dump()


def tool_search_patients_by_criteria(
    diabetes_type: str = "all",
    min_age: int = 0,
    max_age: int = 120,
    had_hypoglycemia: str = "any",     # "yes", "no", "any"
    has_complication: str = "",        # e.g. "neuropathy", "retinopathy"
) -> dict:
    """
    Filter patients by clinical criteria.

    Args:
        diabetes_type: 'T1DM', 'T2DM', or 'all'.
        min_age: Minimum age filter.
        max_age: Maximum age filter.
        had_hypoglycemia: 'yes', 'no', or 'any'.
        has_complication: Keyword to search in complication fields (e.g. 'neuropathy').
    """
    import pandas as pd
    from ..config import T1DM_SUMMARY, T2DM_SUMMARY

    results = []

    summaries_to_load = []
    if diabetes_type.upper() in ("T1DM", "ALL", "all"):
        summaries_to_load.append(("T1DM", T1DM_SUMMARY))
    if diabetes_type.upper() in ("T2DM", "ALL", "all"):
        summaries_to_load.append(("T2DM", T2DM_SUMMARY))

    for dtype, summary_file in summaries_to_load:
        df = pd.read_excel(summary_file)
        for _, row in df.iterrows():
            age = row.get("Age (years)", 0)
            try:
                age = float(age)
            except (TypeError, ValueError):
                continue

            if not (min_age <= age <= max_age):
                continue

            hypo = str(row.get("Hypoglycemia (yes/no)", "")).lower()
            if had_hypoglycemia.lower() == "yes" and hypo != "yes":
                continue
            if had_hypoglycemia.lower() == "no" and hypo != "no":
                continue

            if has_complication:
                comp_fields = " ".join([
                    str(row.get("Acute Diabetic Complications", "")),
                    str(row.get("Diabetic Macrovascular  Complications", "")),
                    str(row.get("Diabetic Microvascular Complications", "")),
                    str(row.get("Comorbidities", "")),
                ]).lower()
                if has_complication.lower() not in comp_fields:
                    continue

            results.append({
                "patient_id": str(row.get("Patient Number", "")),
                "type": dtype,
                "age": age,
                "had_hypoglycemia": hypo,
            })

    return {"count": len(results), "patients": results[:50]}
