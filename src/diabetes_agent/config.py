"""Central configuration: paths, model names, clinical thresholds."""

import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# --- Paths ---
DATA_DIR = Path(os.environ.get(
    "DIABETES_DATA_DIR",
    Path(__file__).parents[4] / "diabetes datasets"
))
T1DM_DIR = DATA_DIR / "Shanghai_T1DM"
T2DM_DIR = DATA_DIR / "Shanghai_T2DM"
T1DM_SUMMARY = DATA_DIR / "Shanghai_T1DM_Summary.xlsx"
T2DM_SUMMARY = DATA_DIR / "Shanghai_T2DM_Summary.xlsx"

CHROMA_DIR = Path(__file__).parents[3] / ".chroma"
CHROMA_COLLECTION = "patient_profiles"

# --- Models ---
ORCHESTRATOR_MODEL = "claude-sonnet-4-6"   # reasoning + routing
CLINICAL_MODEL = "claude-sonnet-4-6"        # clinical interpretation
DATA_MODEL = "claude-haiku-4-5-20251001"    # data tools (cheap + fast)
EMBEDDING_MODEL = "text-embedding-3-small"  # via OpenAI, or swap for local

# --- Clinical Thresholds (ADA / ATTD consensus 2023) ---
CGM_LOW_L2 = 54       # mg/dL — level 2 hypoglycemia (severe)
CGM_LOW_L1 = 70       # mg/dL — level 1 hypoglycemia
CGM_HIGH_L1 = 180     # mg/dL — level 1 hyperglycemia
CGM_HIGH_L2 = 250     # mg/dL — level 2 hyperglycemia

# Hypoglycemia event: contiguous readings below threshold, at least this long
HYPO_EVENT_MIN_DURATION_MINUTES = 15

# Glycemic variability: CV above this = unstable
CV_UNSTABLE_THRESHOLD = 36.0  # %

# TIR targets
TIR_TARGET = 70.0       # % — minimum acceptable
TBR_L1_TARGET = 4.0     # % — maximum acceptable
TBR_L2_TARGET = 1.0     # % — maximum acceptable
TAR_L1_TARGET = 25.0    # % — maximum acceptable
TAR_L2_TARGET = 5.0     # % — maximum acceptable

# Population RAG: number of similar patients to retrieve
RAG_TOP_K = 5
