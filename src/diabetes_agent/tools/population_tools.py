"""Population-level tools: RAG over patient profiles, cohort statistics."""

from __future__ import annotations
from typing import Optional

import chromadb
import pandas as pd
from chromadb.utils import embedding_functions

from ..config import CHROMA_DIR, CHROMA_COLLECTION, RAG_TOP_K
from ..data_loader import (
    list_all_patients, find_patient_file, load_patient_cgm,
    compute_cgm_metrics, load_clinical_summary
)
from ..models import SimilarPatient, PopulationMatch


# ---------------------------------------------------------------------------
# Chroma client — created once at module level, reused across all calls
# ---------------------------------------------------------------------------

_chroma_collection = None


def _get_chroma_collection():
    global _chroma_collection
    if _chroma_collection is None:
        client = chromadb.PersistentClient(path=str(CHROMA_DIR))
        ef = embedding_functions.DefaultEmbeddingFunction()
        _chroma_collection = client.get_or_create_collection(
            name=CHROMA_COLLECTION,
            embedding_function=ef,
            metadata={"hnsw:space": "cosine"},
        )
    return _chroma_collection


# ---------------------------------------------------------------------------
# Patient profile builder for embedding
# ---------------------------------------------------------------------------

def _build_patient_profile_text(
    patient_id: str,
    diabetes_type: str,
    clinical=None,          # pass pre-loaded ClinicalSummary to avoid double fetch
) -> Optional[str]:
    """Build a natural language profile of a patient for embedding."""
    result = find_patient_file(patient_id)
    if result is None:
        return None
    file_path, _ = result

    if clinical is None:
        clinical = load_clinical_summary(patient_id, diabetes_type)

    try:
        readings = load_patient_cgm(file_path)
        metrics = compute_cgm_metrics(patient_id, readings)
    except Exception:
        metrics = None

    parts = [f"Patient {patient_id}, {diabetes_type}."]
    if clinical:
        parts.append(f"Age {clinical.age_years}, {'female' if clinical.gender == 'F' else 'male'}.")
        if clinical.diabetes_duration_years:
            parts.append(f"Diabetes duration {clinical.diabetes_duration_years} years.")
        if clinical.bmi:
            parts.append(f"BMI {clinical.bmi:.1f}.")
        if clinical.hba1c_percent:
            parts.append(f"HbA1c {clinical.hba1c_percent}%.")
        if clinical.microvascular_complications and str(clinical.microvascular_complications).lower() not in ("none", "nan", ""):
            parts.append(f"Microvascular complications: {clinical.microvascular_complications}.")
        if clinical.macrovascular_complications and str(clinical.macrovascular_complications).lower() not in ("none", "nan", ""):
            parts.append(f"Macrovascular complications: {clinical.macrovascular_complications}.")
        if clinical.hypoglycemic_agents:
            parts.append(f"Medications: {clinical.hypoglycemic_agents}.")
        if clinical.had_hypoglycemia is not None:
            parts.append(f"Documented hypoglycemia: {'yes' if clinical.had_hypoglycemia else 'no'}.")

    if metrics:
        parts.append(
            f"CGM: TIR {metrics.tir_percent}%, TBR-L1 {metrics.tbr_l1_percent}%, "
            f"TBR-L2 {metrics.tbr_l2_percent}%, TAR-L1 {metrics.tar_l1_percent}%, "
            f"GMI {metrics.gmi_percent}%, CV {metrics.cv_percent}%, "
            f"MAGE {metrics.mage_mgdl} mg/dL. "
            f"Hypoglycemia events: {len(metrics.hypoglycemia_events)}."
        )

    return " ".join(parts)


# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------

def tool_build_population_index(force_rebuild: bool = False) -> dict:
    """
    Build (or rebuild) the Chroma vector index over all patient profiles.
    This is a one-time operation that must be run before similarity search.

    Args:
        force_rebuild: If True, delete existing index and rebuild from scratch.
    """
    collection = _get_chroma_collection()

    if force_rebuild:
        existing = collection.get()
        if existing["ids"]:
            collection.delete(ids=existing["ids"])

    existing_ids = set(collection.get()["ids"])
    all_patients = list_all_patients()

    added = 0
    skipped = 0
    errors = []

    for patient_id, info in all_patients.items():
        if patient_id in existing_ids:
            skipped += 1
            continue

        # Load clinical summary once and pass it through to avoid double fetch
        clinical = load_clinical_summary(patient_id, info["type"])
        profile_text = _build_patient_profile_text(patient_id, info["type"], clinical=clinical)

        if not profile_text:
            errors.append(patient_id)
            continue

        metadata = {
            "diabetes_type": info["type"],
            "age": float(clinical.age_years) if clinical else 0.0,
            "had_hypoglycemia": str(clinical.had_hypoglycemia) if clinical else "unknown",
            "hba1c": float(clinical.hba1c_percent) if (clinical and clinical.hba1c_percent) else 0.0,
        }

        collection.add(
            ids=[patient_id],
            documents=[profile_text],
            metadatas=[metadata],
        )
        added += 1

    return {
        "status": "complete",
        "indexed": added,
        "already_existed": skipped,
        "errors": errors,
        "total_in_index": collection.count(),
    }


def tool_find_similar_patients(patient_id: str, top_k: int = RAG_TOP_K) -> dict:
    """
    Find the most similar patients in the cohort to the given patient using vector similarity.

    Args:
        patient_id: Reference patient to find matches for.
        top_k: Number of similar patients to return.
    """
    result = find_patient_file(patient_id)
    if result is None:
        return {"error": f"Patient '{patient_id}' not found."}

    file_path, diabetes_type = result
    collection = _get_chroma_collection()

    if collection.count() == 0:
        return {"error": "Population index not built. Call build_population_index() first."}

    profile_text = _build_patient_profile_text(patient_id, diabetes_type)
    if not profile_text:
        return {"error": "Could not build profile for query patient."}

    results = collection.query(
        query_texts=[profile_text],
        n_results=min(top_k + 1, collection.count()),  # +1 to exclude self
        include=["documents", "metadatas", "distances"],
    )

    similar = []
    for i, pid in enumerate(results["ids"][0]):
        if pid == patient_id:
            continue
        dist = results["distances"][0][i]
        # Chroma cosine space returns distances in [0, 2].
        # Clamp to [0, 1] to avoid negative similarity for dissimilar docs.
        similarity = max(0.0, 1.0 - dist)
        meta = results["metadatas"][0][i]
        similar.append({
            "patient_id": pid,
            "diabetes_type": meta.get("diabetes_type"),
            "similarity_score": round(similarity, 3),
            "age_years": meta.get("age"),
            "hba1c_percent": meta.get("hba1c"),
            "had_hypoglycemia": meta.get("had_hypoglycemia"),
        })
        if len(similar) >= top_k:
            break

    return {"query_patient": patient_id, "similar_patients": similar}


def tool_cohort_statistics(diabetes_type: str = "all") -> dict:
    """
    Compute population-level statistics across all patients in the cohort.

    Args:
        diabetes_type: 'T1DM', 'T2DM', or 'all'.
    """
    from ..config import T1DM_SUMMARY, T2DM_SUMMARY

    dfs = []
    if diabetes_type.upper() in ("T1DM", "ALL", "all"):
        df = pd.read_excel(T1DM_SUMMARY)
        df["_type"] = "T1DM"
        dfs.append(df)
    if diabetes_type.upper() in ("T2DM", "ALL", "all"):
        df = pd.read_excel(T2DM_SUMMARY)
        df["_type"] = "T2DM"
        dfs.append(df)

    combined = pd.concat(dfs, ignore_index=True)
    stats = {}
    for dtype in combined["_type"].unique():
        sub = combined[combined["_type"] == dtype]
        hypo_col = "Hypoglycemia (yes/no)"
        hypo_count = (sub[hypo_col].str.lower() == "yes").sum() if hypo_col in sub.columns else 0

        # Use pd.to_numeric to safely handle "/" and "--" sentinel strings
        age_series = pd.to_numeric(sub["Age (years)"], errors="coerce").dropna()
        hba1c_series = pd.to_numeric(sub["HbA1c (mmol/mol)"], errors="coerce").dropna()

        stats[dtype] = {
            "n_patients": int(len(sub)),
            "age_mean": round(float(age_series.mean()), 1) if len(age_series) else None,
            "age_range": [int(age_series.min()), int(age_series.max())] if len(age_series) else [None, None],
            "gender_female_pct": round(float((sub["Gender (Female=1, Male=2)"] == 1).mean()) * 100, 1),
            "hypoglycemia_prevalence_pct": round(float(hypo_count / len(sub)) * 100, 1),
            "hba1c_mmol_mean": round(float(hba1c_series.mean()), 1) if len(hba1c_series) else None,
        }

    return {"cohort_statistics": stats}


def tool_rank_patients_by_metric(
    metric: str,
    diabetes_type: str = "all",
    ascending: bool = True,
    top_n: int = 10,
) -> dict:
    """
    Rank all patients by a CGM metric. Requires computing metrics for each patient.
    Note: this can take 30-60 seconds for large cohorts.

    Args:
        metric: One of 'tir', 'tbr_l1', 'tbr_l2', 'tar_l1', 'tar_l2', 'cv', 'gmi', 'mage'.
        diabetes_type: 'T1DM', 'T2DM', or 'all'.
        ascending: If True, lowest values first.
        top_n: Number of patients to return.
    """
    all_patients = list_all_patients()
    metric_map = {
        "tir": "tir_percent", "tbr_l1": "tbr_l1_percent", "tbr_l2": "tbr_l2_percent",
        "tar_l1": "tar_l1_percent", "tar_l2": "tar_l2_percent",
        "cv": "cv_percent", "gmi": "gmi_percent", "mage": "mage_mgdl",
    }
    field = metric_map.get(metric.lower())
    if not field:
        return {"error": f"Unknown metric '{metric}'. Valid: {list(metric_map.keys())}"}

    rows = []
    for pid, info in all_patients.items():
        if diabetes_type.upper() not in ("ALL", "all") and info["type"] != diabetes_type.upper():
            continue
        try:
            readings = load_patient_cgm(info["file"])
            m = compute_cgm_metrics(pid, readings)
            rows.append({"patient_id": pid, "type": info["type"], metric: getattr(m, field)})
        except Exception:
            continue

    rows.sort(key=lambda r: r[metric], reverse=not ascending)
    return {"metric": metric, "diabetes_type": diabetes_type, "ranked": rows[:top_n]}
