# DiabetesInsight — Multi-Agent Clinical CGM Analysis

A multi-agent clinical decision support system that reasons over real CGM (continuous glucose monitoring) data from 125 diabetes patients. Built to demonstrate production-grade agentic LLM engineering: LangGraph orchestration, tool use, RAG-based population search, Pydantic typed outputs, and LLM evaluation.

**Dataset:** Shanghai T1DM & T2DM dataset — Nature Scientific Data 2023 ([doi:10.1038/s41597-023-02084-4](https://doi.org/10.1038/s41597-023-02084-4))  
**Patients:** 16 T1DM + 109 T2DM, each with CGM time-series + full clinical lab panel  
**Stack:** Python · Anthropic Claude API · LangGraph · Chroma · Pydantic · Rich

---

## What It Does

Given a patient ID or a clinical research question, the system:

1. **Loads & computes** — parses CGM Excel files, computes all ADA-standard glycemic metrics (TIR, GMI, CV, MAGE, hypoglycemia events)
2. **Searches the cohort** — finds similar patients via vector similarity search over embedded clinical profiles (Chroma RAG)
3. **Interprets clinically** — cross-references metrics with complications, medications, and lab values
4. **Generates a report** — structured clinical summary a doctor could present at a case conference

---

## Agent Architecture

```
User Query
    │
    ▼
Orchestrator (claude-sonnet-4-6)
    │ routes by query type
    ├──────────────────────┐
    ▼                      ▼
Data Agent            Population Query
(claude-haiku)        (claude-haiku)
    │
    ▼
Population Agent   ← RAG: Chroma similarity search
(claude-haiku)
    │
    ▼
Clinical Agent     ← Interprets metrics + complications
(claude-sonnet-4-6)
    │
    ▼
Report Agent       ← Structured clinical report
(claude-sonnet-4-6)
```

**LangGraph** manages state across agents. **MemorySaver** preserves session context across turns.

---

## Skills Demonstrated

| Skill | Implementation |
|---|---|
| Tool use / function calling | 10 tools across 4 agents |
| Pydantic structured outputs | `CGMMetrics`, `ClinicalSummary`, `PatientReport`, `AgentState` |
| RAG + vector DB | Patient profiles embedded → Chroma → similarity search |
| Multi-agent LangGraph | 5-node graph with conditional routing |
| Session memory | `MemorySaver` persists state across conversation turns |
| LLM evaluation | 3-eval harness: metric accuracy, hypoglycemia recall, LLM-as-judge |
| Model routing | Haiku for data tools, Sonnet for clinical reasoning |
| Async-ready design | Tool layer is pure Python, async upgrade path clear |

---

## Quickstart

### 1. Install

```bash
cd projects/diabetes_agent
python -m venv venv
source venv/bin/activate
pip install -e ".[dev]"
```

### 2. Configure

```bash
cp .env.example .env
# Edit .env: set ANTHROPIC_API_KEY and DIABETES_DATA_DIR
```

### 3. Build the population index (one-time)

```bash
diabetes-agent build-index
```

### 4. Run

**Interactive chat:**
```bash
diabetes-agent chat
diabetes-agent chat --patient 1001
```

**Single patient report:**
```bash
diabetes-agent analyze 2034 --output report.md
```

**Cohort overview:**
```bash
diabetes-agent cohort
```

### 5. Run evals

```bash
python evals/run_evals.py
```

### 6. Run tests

```bash
pytest tests/ -v
```

---

## Clinical Metrics Reference

All metrics follow ADA/ATTD 2023 consensus guidelines:

| Metric | Definition | Target |
|---|---|---|
| TIR | % readings 70–180 mg/dL | >70% |
| TBR-L1 | % readings 54–69 mg/dL | <4% |
| TBR-L2 | % readings <54 mg/dL | <1% |
| TAR-L1 | % readings 181–250 mg/dL | <25% |
| TAR-L2 | % readings >250 mg/dL | <5% |
| GMI | 3.31 + 0.02392 × mean glucose | Estimates HbA1c |
| CV | (std/mean) × 100 | <36% = stable |
| MAGE | Mean amplitude of glycemic excursions | <140 mg/dL |

---

## Project Structure

```
diabetes_agent/
├── src/diabetes_agent/
│   ├── config.py          # thresholds, paths, model names
│   ├── models.py          # all Pydantic models
│   ├── data_loader.py     # Excel parsing + metric computation
│   ├── tools/             # 10 tools (cgm, patient, population)
│   ├── agents/prompts.py  # all system prompts
│   ├── graph.py           # LangGraph graph
│   └── cli.py             # Typer CLI
├── evals/run_evals.py     # 3-eval harness
├── tests/test_metrics.py  # unit tests for CGM computation
└── PLAN.md                # full implementation plan
```

---

## Example Output

```
## Patient Overview
Patient 1001 — T1DM, 66F, diabetes duration 10 years
Complications: neuropathy, retinopathy, peripheral arterial disease
Medications: Humulin R + insulin detemir + acarbose

## Glycemic Control Summary
⚠ TIR: 62.3%      (target >70%)
✗ TBR-L1: 8.1%    (target <4%)   ← significant
✗ TBR-L2: 1.2%    (target <1%)
⚠ TAR-L1: 24.1%   (target <25%)
   GMI: 8.4%       (measured HbA1c: 12.8% — discrepancy flagged)
⚠ CV: 38.2%        (target <36%)
   MAGE: 94.3 mg/dL

## Hypoglycemia Analysis
7 events detected. Longest: 75 min (nadir 49 mg/dL) at 03:14.
⚠ Nocturnal hypoglycemia with documented neuropathy → impaired 
  hypoglycemia awareness risk.

## Population Context
3 similar patients found (T1DM, age 60-70, duration >8yr).
This patient's TIR is at the 23rd percentile of the cohort.
```

---

## Data Citation

Zhao, Q. et al. "Shanghai T1DM and T2DM Dataset." *Scientific Data* 10, 291 (2023). https://doi.org/10.1038/s41597-023-02084-4
