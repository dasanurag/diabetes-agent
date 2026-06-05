"""Parse patient Excel files and compute all CGM metrics."""

from __future__ import annotations
import glob
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from .config import (
    T1DM_DIR, T2DM_DIR, T1DM_SUMMARY, T2DM_SUMMARY,
    CGM_LOW_L1, CGM_LOW_L2, CGM_HIGH_L1, CGM_HIGH_L2,
    HYPO_EVENT_MIN_DURATION_MINUTES,
    TIR_TARGET, TBR_L1_TARGET, TBR_L2_TARGET, TAR_L1_TARGET, TAR_L2_TARGET,
    CV_UNSTABLE_THRESHOLD,
)
from .models import CGMReading, ClinicalSummary, CGMMetrics, GlycemicEvent


# ---------------------------------------------------------------------------
# Summary file cache — loaded once per diabetes type, never re-read from disk
# ---------------------------------------------------------------------------

_summary_cache: dict[str, pd.DataFrame] = {}


def _get_summary_df(diabetes_type: str) -> pd.DataFrame:
    """Return cached summary DataFrame, loading from disk on first access."""
    if diabetes_type not in _summary_cache:
        path = T1DM_SUMMARY if diabetes_type == "T1DM" else T2DM_SUMMARY
        _summary_cache[diabetes_type] = pd.read_excel(path)
    return _summary_cache[diabetes_type]


# ---------------------------------------------------------------------------
# Patient discovery
# ---------------------------------------------------------------------------

@lru_cache(maxsize=1)
def list_all_patients() -> dict[str, dict]:
    """Return dict of patient_id → {type, file_path}. Result is cached."""
    patients = {}
    for f in sorted(glob.glob(str(T1DM_DIR / "*.xl*"))):
        pid = Path(f).stem
        patients[pid] = {"type": "T1DM", "file": f}
    for f in sorted(glob.glob(str(T2DM_DIR / "*.xl*"))):
        pid = Path(f).stem
        patients[pid] = {"type": "T2DM", "file": f}
    return patients


def find_patient_file(patient_id: str) -> Optional[tuple[str, str]]:
    """Find (file_path, diabetes_type) for a given patient_id prefix (e.g. '1001')."""
    all_patients = list_all_patients()
    if patient_id in all_patients:
        p = all_patients[patient_id]
        return p["file"], p["type"]
    # Prefix match: require underscore after the numeric part to avoid
    # '1001' matching a hypothetical '10010_...' patient.
    for pid, p in all_patients.items():
        if pid.startswith(patient_id + "_") or pid == patient_id:
            return p["file"], p["type"]
    return None


# ---------------------------------------------------------------------------
# Row value helpers (defined once, not inside the loop)
# ---------------------------------------------------------------------------

def _safe_float(v) -> Optional[float]:
    try:
        return float(v) if pd.notna(v) else None
    except (TypeError, ValueError):
        return None


_MISSING_STRINGS = frozenset({"", "data not available", "未记录", "/", "--", "N/A", "n/a"})


def _safe_str(v) -> Optional[str]:
    try:
        if pd.isna(v):
            return None
    except (TypeError, ValueError):
        pass
    s = str(v).strip()
    return None if s in _MISSING_STRINGS else s


# ---------------------------------------------------------------------------
# Raw data parsing
# ---------------------------------------------------------------------------

@lru_cache(maxsize=256)
def load_patient_cgm(file_path: str) -> list[CGMReading]:
    """Parse a patient Excel file into CGMReading objects. Result is cached by path."""
    df = pd.read_excel(file_path)
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df = df.dropna(subset=["Date"]).sort_values("Date").reset_index(drop=True)

    readings = []
    for _, row in df.iterrows():
        readings.append(CGMReading(
            timestamp=row["Date"],
            cgm_mgdl=_safe_float(row.get("CGM (mg / dl)")),
            cbg_mgdl=_safe_float(row.get("CBG (mg / dl)")),
            blood_ketone_mmol=_safe_float(row.get("Blood Ketone (mmol / L)")),
            dietary_intake=_safe_str(row.get("Dietary intake")),
            insulin_sc_units=_safe_float(row.get("Insulin dose - s.c.")),
            non_insulin_agent=_safe_str(row.get("Non-insulin hypoglycemic agents")),
            csii_bolus_units=_safe_float(row.get("CSII - bolus insulin (Novolin R, IU)")),
            csii_basal_rate=_safe_float(row.get("CSII - basal insulin (Novolin R, IU / H)")),
            insulin_iv_units=_safe_float(row.get("Insulin dose - i.v.")),
        ))
    return readings


def load_clinical_summary(patient_id: str, diabetes_type: str) -> Optional[ClinicalSummary]:
    """Load clinical summary for a patient. Uses cached DataFrame — no disk I/O after first call."""
    df = _get_summary_df(diabetes_type)

    match = df[df["Patient Number"].astype(str) == patient_id]
    if match.empty:
        match = df[df["Patient Number"].astype(str).str.startswith(patient_id.split("_")[0])]
    if match.empty:
        return None

    row = match.iloc[0]

    def _get(col, default=None):
        v = row.get(col, default)
        if v is None:
            return default
        try:
            if pd.isna(v):
                return default
        except (TypeError, ValueError):
            pass
        if str(v).strip() in ("/", "--", "N/A", "n/a", ""):
            return default
        return v

    gender_code = _get("Gender (Female=1, Male=2)")
    gender = "F" if gender_code == 1 else ("M" if gender_code == 2 else "Unknown")

    hypo_raw = str(_get("Hypoglycemia (yes/no)", "")).lower()
    had_hypo = True if hypo_raw == "yes" else (False if hypo_raw == "no" else None)

    hba1c = _get("HbA1c (mmol/mol)")
    hba1c_pct = None
    if hba1c and isinstance(hba1c, (int, float)):
        # IFCC → NGSP conversion: NGSP(%) = IFCC(mmol/mol) / 10.929 + 2.15
        hba1c_pct = round((hba1c / 10.929) + 2.15, 1)

    dur_col = "Duration of Diabetes  (years)" if diabetes_type == "T1DM" else "Duration of diabetes (years)"

    return ClinicalSummary(
        patient_id=patient_id,
        diabetes_type=diabetes_type,
        gender=gender,
        age_years=float(_get("Age (years)", 0)),
        bmi=_get("BMI (kg/m2)"),
        diabetes_duration_years=_get(dur_col),
        acute_complications=_get("Acute Diabetic Complications"),
        macrovascular_complications=_get("Diabetic Macrovascular  Complications"),
        microvascular_complications=_get("Diabetic Microvascular Complications"),
        comorbidities=_get("Comorbidities"),
        hypoglycemic_agents=_get("Hypoglycemic Agents"),
        other_agents=_get("Other Agents"),
        hba1c_mmol_mol=hba1c,
        hba1c_percent=hba1c_pct,
        fasting_glucose_mgdl=_get("Fasting Plasma Glucose (mg/dl)"),
        postprandial_glucose_mgdl=_get("2-hour Postprandial Plasma Glucose (mg/dl)"),
        fasting_cpeptide_nmol=_get("Fasting C-peptide (nmol/L)"),
        fasting_insulin_pmol=_get("Fasting Insulin (pmol/L)"),
        total_cholesterol_mmol=_get("Total Cholesterol (mmol/L)"),
        triglyceride_mmol=_get("Triglyceride (mmol/L)"),
        hdl_mmol=_get("High-Density Lipoprotein Cholesterol (mmol/L)"),
        ldl_mmol=_get("Low-Density Lipoprotein Cholesterol (mmol/L)"),
        creatinine_umol=_get("Creatinine (umol/L)"),
        egfr=_get("Estimated Glomerular Filtration Rate  (ml/min/1.73m2) "),
        uric_acid_mmol=_get("Uric Acid (mmol/L)"),
        had_hypoglycemia=had_hypo,
    )


# ---------------------------------------------------------------------------
# CGM metric computation
# ---------------------------------------------------------------------------

def _detect_events(
    values: np.ndarray,
    timestamps: list[datetime],
    below: Optional[float],
    above: Optional[float],
    event_type: str,
    min_duration_minutes: float = HYPO_EVENT_MIN_DURATION_MINUTES,
) -> list[GlycemicEvent]:
    """Generic event detector for hypo/hyperglycemia episodes."""
    events = []
    in_event = False
    event_start_idx = 0

    for i, v in enumerate(values):
        condition = (below is not None and v < below) or (above is not None and v > above)
        if condition and not in_event:
            in_event = True
            event_start_idx = i
        elif not condition and in_event:
            seg = values[event_start_idx:i]
            t_start = timestamps[event_start_idx]
            t_end = timestamps[i - 1]
            duration = (t_end - t_start).total_seconds() / 60
            if duration >= min_duration_minutes:
                extreme = float(np.min(seg)) if below is not None else float(np.max(seg))
                events.append(GlycemicEvent(
                    start=t_start,
                    end=t_end,
                    duration_minutes=round(duration, 1),
                    type=event_type,
                    nadir_or_peak=extreme,
                    mean_value=round(float(np.mean(seg)), 1),
                ))
            in_event = False

    # Close any event that extends to the very last reading
    if in_event:
        seg = values[event_start_idx:]
        t_start = timestamps[event_start_idx]
        t_end = timestamps[-1]
        duration = (t_end - t_start).total_seconds() / 60
        if duration >= min_duration_minutes:
            extreme = float(np.min(seg)) if below is not None else float(np.max(seg))
            events.append(GlycemicEvent(
                start=t_start,
                end=t_end,
                duration_minutes=round(duration, 1),
                type=event_type,
                nadir_or_peak=extreme,
                mean_value=round(float(np.mean(seg)), 1),
            ))

    return events


def _compute_mage(values: np.ndarray) -> float:
    """
    Mean Amplitude of Glycemic Excursions — simplified one-sided estimate.

    Counts upward excursions only (local peak minus preceding nadir) where
    the amplitude exceeds 1 SD. This is an approximation of the full MAGE
    algorithm, which alternates between upward and downward excursions
    starting from the first qualifying excursion direction.
    """
    if len(values) < 2:
        return 0.0
    sd = float(np.std(values))
    excursions = []
    i = 1
    while i < len(values) - 1:
        if values[i] > values[i - 1] and values[i] > values[i + 1]:
            # Local peak — find preceding local nadir
            j = i - 1
            while j > 0 and values[j] > values[j - 1]:
                j -= 1
            diff = values[i] - values[j]
            if diff > sd:
                excursions.append(diff)
        i += 1
    return round(float(np.mean(excursions)) if excursions else 0.0, 1)


def compute_cgm_metrics(patient_id: str, readings: list[CGMReading]) -> CGMMetrics:
    """Compute all ADA-standard CGM metrics from a list of readings."""
    cgm_vals = [r.cgm_mgdl for r in readings if r.cgm_mgdl is not None]
    timestamps = [r.timestamp for r in readings if r.cgm_mgdl is not None]

    if not cgm_vals:
        raise ValueError(f"No valid CGM readings for patient {patient_id}")

    arr = np.array(cgm_vals, dtype=float)

    mean_g = float(np.mean(arr))
    std_g = float(np.std(arr))
    cv = round((std_g / mean_g) * 100, 1) if mean_g > 0 else 0.0

    tir = round(float(np.mean((arr >= CGM_LOW_L1) & (arr <= CGM_HIGH_L1))) * 100, 1)
    tbr_l1 = round(float(np.mean((arr >= CGM_LOW_L2) & (arr < CGM_LOW_L1))) * 100, 1)
    tbr_l2 = round(float(np.mean(arr < CGM_LOW_L2)) * 100, 1)
    tar_l1 = round(float(np.mean((arr > CGM_HIGH_L1) & (arr <= CGM_HIGH_L2))) * 100, 1)
    tar_l2 = round(float(np.mean(arr > CGM_HIGH_L2)) * 100, 1)

    # GMI: 3.31 + 0.02392 × mean_glucose (mg/dL) → % equivalent of HbA1c
    gmi = round(3.31 + 0.02392 * mean_g, 1)

    mage = _compute_mage(arr)

    days = (timestamps[-1] - timestamps[0]).total_seconds() / 86400 if len(timestamps) > 1 else 0

    hypo_l2_events = _detect_events(arr, timestamps, below=CGM_LOW_L2, above=None, event_type="hypoglycemia_L2")
    hypo_l1_events = _detect_events(arr, timestamps, below=CGM_LOW_L1, above=None, event_type="hypoglycemia_L1")
    hypo_l1_only = [e for e in hypo_l1_events if e.nadir_or_peak >= CGM_LOW_L2]

    hyper_l1_events = _detect_events(arr, timestamps, below=None, above=CGM_HIGH_L1, event_type="hyperglycemia_L1")
    hyper_l2_events = _detect_events(arr, timestamps, below=None, above=CGM_HIGH_L2, event_type="hyperglycemia_L2")
    hyper_l1_only = [e for e in hyper_l1_events if e.nadir_or_peak <= CGM_HIGH_L2]

    return CGMMetrics(
        patient_id=patient_id,
        n_readings=len(arr),
        monitoring_days=round(days, 1),
        mean_glucose_mgdl=round(mean_g, 1),
        std_glucose_mgdl=round(std_g, 1),
        cv_percent=cv,
        tir_percent=tir,
        tbr_l1_percent=tbr_l1,
        tbr_l2_percent=tbr_l2,
        tar_l1_percent=tar_l1,
        tar_l2_percent=tar_l2,
        gmi_percent=gmi,
        mage_mgdl=mage,
        hypoglycemia_events=hypo_l2_events + hypo_l1_only,
        hyperglycemia_events=hyper_l2_events + hyper_l1_only,
        tir_below_target=tir < TIR_TARGET,
        tbr_l1_above_target=tbr_l1 > TBR_L1_TARGET,
        tbr_l2_above_target=tbr_l2 > TBR_L2_TARGET,
        tar_l1_above_target=tar_l1 > TAR_L1_TARGET,
        tar_l2_above_target=tar_l2 > TAR_L2_TARGET,
        cv_unstable=cv > CV_UNSTABLE_THRESHOLD,
    )
