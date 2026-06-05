"""All Pydantic data models for the system."""

from __future__ import annotations
from datetime import datetime
from typing import Optional
from pydantic import BaseModel, Field, field_validator


# ---------------------------------------------------------------------------
# Raw data models
# ---------------------------------------------------------------------------

class CGMReading(BaseModel):
    timestamp: datetime
    cgm_mgdl: Optional[float] = None
    cbg_mgdl: Optional[float] = None
    blood_ketone_mmol: Optional[float] = None
    dietary_intake: Optional[str] = None
    insulin_sc_units: Optional[float] = None
    non_insulin_agent: Optional[str] = None
    csii_bolus_units: Optional[float] = None
    csii_basal_rate: Optional[float] = None
    insulin_iv_units: Optional[float] = None


class ClinicalSummary(BaseModel):
    patient_id: str
    diabetes_type: str                          # "T1DM" or "T2DM"
    gender: str                                  # "F" or "M"
    age_years: float
    bmi: Optional[float] = None
    diabetes_duration_years: Optional[float] = None

    # Complications
    acute_complications: Optional[str] = None
    macrovascular_complications: Optional[str] = None
    microvascular_complications: Optional[str] = None
    comorbidities: Optional[str] = None

    # Medications
    hypoglycemic_agents: Optional[str] = None
    other_agents: Optional[str] = None

    # Lab values
    hba1c_mmol_mol: Optional[float] = None
    # IFCC → NGSP conversion: NGSP(%) = IFCC(mmol/mol) / 10.929 + 2.15
    hba1c_percent: Optional[float] = None
    fasting_glucose_mgdl: Optional[float] = None
    postprandial_glucose_mgdl: Optional[float] = None
    fasting_cpeptide_nmol: Optional[float] = None
    fasting_insulin_pmol: Optional[float] = None
    total_cholesterol_mmol: Optional[float] = None
    triglyceride_mmol: Optional[float] = None
    hdl_mmol: Optional[float] = None
    ldl_mmol: Optional[float] = None
    creatinine_umol: Optional[float] = None
    egfr: Optional[float] = None
    uric_acid_mmol: Optional[float] = None

    # Outcome
    had_hypoglycemia: Optional[bool] = None

    @field_validator("hba1c_percent", mode="before")
    @classmethod
    def compute_hba1c_percent(cls, v, info):
        """Fall back to computing from mmol/mol if percent not directly provided."""
        if v is not None:
            return v
        mmol = info.data.get("hba1c_mmol_mol")
        if mmol and isinstance(mmol, (int, float)):
            return round((mmol / 10.929) + 2.15, 1)
        return None


# ---------------------------------------------------------------------------
# Computed CGM metrics
# ---------------------------------------------------------------------------

class GlycemicEvent(BaseModel):
    start: datetime
    end: datetime
    duration_minutes: float
    type: str           # "hypoglycemia_L1", "hypoglycemia_L2", "hyperglycemia_L1", "hyperglycemia_L2"
    nadir_or_peak: float
    mean_value: float


class CGMMetrics(BaseModel):
    patient_id: str
    n_readings: int
    monitoring_days: float

    mean_glucose_mgdl: float
    std_glucose_mgdl: float
    cv_percent: float

    tir_percent: float          # 70-180
    tbr_l1_percent: float       # 54-69
    tbr_l2_percent: float       # <54
    tar_l1_percent: float       # 181-250
    tar_l2_percent: float       # >250

    gmi_percent: float          # glucose management indicator
    mage_mgdl: float            # mean amplitude of glycemic excursions (simplified)

    hypoglycemia_events: list[GlycemicEvent] = Field(default_factory=list)
    hyperglycemia_events: list[GlycemicEvent] = Field(default_factory=list)

    # Flags vs. ADA targets
    tir_below_target: bool
    tbr_l1_above_target: bool
    tbr_l2_above_target: bool
    tar_l1_above_target: bool
    tar_l2_above_target: bool
    cv_unstable: bool


# ---------------------------------------------------------------------------
# Population / RAG models
# ---------------------------------------------------------------------------

class PatientEmbeddingDoc(BaseModel):
    """What gets embedded and stored in Chroma for each patient."""
    patient_id: str
    diabetes_type: str
    text: str


class SimilarPatient(BaseModel):
    patient_id: str
    diabetes_type: str
    similarity_score: float
    age_years: float
    diabetes_duration_years: Optional[float]
    tir_percent: Optional[float]
    hba1c_percent: Optional[float]
    shared_complications: list[str] = Field(default_factory=list)


class PopulationMatch(BaseModel):
    query_patient_id: str
    similar_patients: list[SimilarPatient]
    cohort_percentile_tir: Optional[float] = None
    cohort_median_tir: Optional[float] = None


# ---------------------------------------------------------------------------
# Agent output models
# ---------------------------------------------------------------------------

class ClinicalConcern(BaseModel):
    severity: str       # "warning", "critical"
    category: str       # "hypoglycemia_risk", "glycemic_control", "renal", etc.
    description: str
    recommendation: str


class ClinicalInterpretation(BaseModel):
    patient_id: str
    overall_control: str            # "well-controlled", "suboptimal", "poor"
    key_findings: list[str]
    concerns: list[ClinicalConcern]
    medication_context: str
    gmi_hba1c_discrepancy: Optional[str] = None


class PatientReport(BaseModel):
    patient_id: str
    generated_at: datetime
    diabetes_type: str
    clinical_summary: ClinicalSummary
    cgm_metrics: CGMMetrics
    interpretation: ClinicalInterpretation
    population_comparison: Optional[PopulationMatch]
    narrative_report: str
