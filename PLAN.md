# DiabetesInsight — Multi-Agent Clinical Decision Support System
## Project Plan & Architecture

**Project path:** `projects/diabetes_agent/`  
**Data source:** Shanghai T1DM (16 patients) + T2DM (109 patients) dataset  
**Created:** 2026-05-29  
**Upskill targets covered:** Tool use, Pydantic structured outputs, RAG + vector DB, LangGraph multi-agent, session memory, LLM evaluation, MCP protocol

---

## Table of Contents

1. [What We're Building](#1-what-were-building)
2. [Dataset Description](#2-dataset-description)
3. [Clinical Metrics Computed](#3-clinical-metrics-computed)
4. [System Architecture](#4-system-architecture)
5. [Skills Coverage Map](#5-skills-coverage-map)
6. [Implementation Phases](#6-implementation-phases)
7. [File Structure](#7-file-structure)
8. [Example Interactions](#8-example-interactions)
9. [CV / Portfolio Notes](#9-cv--portfolio-notes)
10. [Design Decisions & Rationale](#10-design-decisions--rationale)
    - 10.1 Why LangGraph (not ReAct / CrewAI / AutoGen)
    - 10.2 Why four agents (not one, not seven)
    - 10.3 Why Chroma (not Pinecone / pgvector / Weaviate)
    - 10.4 Why the tool design is the way it is
    - 10.5 Why Pydantic for everything
    - 10.6 Why Haiku for data agents, Sonnet for clinical reasoning
    - 10.7 Why local embeddings (not OpenAI text-embedding-3-small)
    - 10.8 Why MemorySaver (not SQLite/Postgres checkpointer)
    - 10.9 Why the evaluation design is structured this way
11. [Alternative Approaches That Would Also Have Worked](#11-alternative-approaches-that-would-also-have-worked)
    - A: Single-agent ReAct pattern
    - B: CrewAI multi-agent
    - C: OpenAI Assistants API
    - D: OpenAI embeddings for RAG
    - E: LlamaIndex instead of custom RAG
    - F: Fine-tuned model instead of prompt engineering + RAG
12. [Extensions & Future Work](#12-extensions--future-work)
    - 1: Human-in-the-loop checkpoint (1–2 days)
    - 2: Parallel agent execution (2–3 days)
    - 3: MCP server (1 week)
    - 4: Streaming CLI output (2–3 days)
    - 5: Longitudinal patient tracking (1 week)
    - 6: Hypoglycemia risk prediction ML model (1–2 weeks)
    - 7: Expanded evaluation suite (1 week)
    - 8: Web API + frontend (1–2 weeks)
    - 9: LangSmith tracing integration (1–2 days)
    - 10: Prompt caching (1 day)
    - 11: Synthetic data augmentation for evals (3–4 days)
13. [Known Limitations](#13-what-this-system-is-not-known-limitations)

---

## 1. What We're Building

A multi-agent clinical decision support system that reasons over real CGM (continuous glucose monitoring) time-series data combined with clinical lab data for 125 diabetes patients. Given a patient ID or a research question, the system:

- Computes all standard clinical CGM metrics (TIR, GMI, hypoglycemia events, glycemic variability)
- Interprets metrics in clinical context (complications, medications, lab results)
- Finds similar patients in the cohort via RAG (semantic search over embedded patient profiles)
- Generates a structured clinical summary report
- Answers population-level research questions across the full cohort

This is genuinely useful work — not a toy demo. The dataset is real hospital data from Shanghai Sixth People's Hospital published in Nature Scientific Data (2023).

---

## 2. Dataset Description

### Source
Shanghai T1DM and T2DM dataset — Nature Scientific Data 2023  
DOI: 10.1038/s41597-023-02084-4

### Structure
```
diabetes datasets/
├── Shanghai_T1DM/           # 16 patients, 16 Excel files
├── Shanghai_T1DM_Summary.xlsx   # clinical labs + demographics for all T1DM
├── Shanghai_T2DM/           # 109 patients, 109 Excel files  
└── Shanghai_T2DM_Summary.xlsx   # clinical labs + demographics for all T2DM
```

### Per-Patient File (CGM time series, 15-min intervals)
| Column | Description |
|---|---|
| Date | Timestamp (datetime) |
| CGM (mg/dl) | Continuous glucose reading every 15 min |
| CBG (mg/dl) | Capillary blood glucose (fingerstick calibration) |
| Blood Ketone (mmol/L) | Ketone measurement (relevant for T1DM DKA risk) |
| Dietary intake | Meal description (often "data not available") |
| Insulin dose - s.c. | Subcutaneous insulin (units) |
| Non-insulin hypoglycemic agents | Oral medications (e.g. "metformin 0.5 g") |
| CSII - bolus insulin | Insulin pump bolus dose |
| CSII - basal insulin | Insulin pump basal rate |
| Insulin dose - i.v. | IV insulin (hospital setting) |

### Summary File (one row per patient visit)
33 columns including:
- Demographics: age, gender, height, weight, BMI
- Diabetes history: type, duration, complications (macro/microvascular, acute)
- Lab panel: HbA1c, glycated albumin, fasting/postprandial glucose & insulin & C-peptide
- Lipids: cholesterol, triglycerides, HDL, LDL
- Renal: creatinine, eGFR, uric acid, BUN
- Outcome: Hypoglycemia (yes/no) during monitoring period

### Dataset Size
- **T1DM:** 16 patients, age 37–73, 14/16 had hypoglycemia events
- **T2DM:** 109 patients, age 22–97, 10/109 had hypoglycemia events
- Each patient file: ~500–1500 rows (3–10 days of CGM at 15-min intervals)

---

## 3. Clinical Metrics Computed

All metrics follow ADA (American Diabetes Association) and ATTD (Advanced Technologies & Treatments for Diabetes) consensus guidelines.

| Metric | Formula / Definition | Clinical Target |
|---|---|---|
| TIR | % readings 70–180 mg/dL | >70% |
| TBR-L1 | % readings 54–69 mg/dL (level 1 low) | <4% |
| TBR-L2 | % readings <54 mg/dL (level 2 low) | <1% |
| TAR-L1 | % readings 181–250 mg/dL (level 1 high) | <25% |
| TAR-L2 | % readings >250 mg/dL (level 2 high) | <5% |
| GMI | 3.31 + 0.02392 × mean_glucose | Estimates HbA1c |
| CV (%) | (std / mean) × 100 | <36% = stable |
| MAGE | Mean Amplitude of Glycemic Excursions | <140 mg/dL |
| Hypoglycemia events | Contiguous readings <70 mg/dL, ≥15 min | Count + duration |
| Hyperglycemia events | Contiguous readings >180 mg/dL, ≥15 min | Count + duration |
| Mean glucose | Simple mean of CGM readings | — |
| SD glucose | Standard deviation | — |

---

## 4. System Architecture

### Agent Graph (LangGraph)

```
User Query
    │
    ▼
┌─────────────────────────────────┐
│         Orchestrator            │  ← Claude Sonnet — routes to correct agents
│  (decides which agents to call) │    based on query type
└────────┬──────────┬─────────────┘
         │          │
    ┌────▼────┐ ┌───▼──────────┐
    │  Data   │ │  Population  │
    │  Agent  │ │    Agent     │
    │         │ │  (RAG over   │
    │ Tools:  │ │  all 125     │
    │ load_   │ │  patients)   │
    │ patient │ │              │
    │ compute_│ │ Tools:       │
    │ metrics │ │ search_      │
    │ list_   │ │ similar_pts  │
    │ patients│ │ cohort_stats │
    └────┬────┘ └───┬──────────┘
         │          │
    ┌────▼──────────▼────────────┐
    │      Clinical Agent         │  ← Interprets numbers in clinical context
    │                             │    Cross-refs complications, meds, labs
    │ Tools:                      │
    │ interpret_metrics           │
    │ flag_clinical_concerns      │
    │ medication_context          │
    └────────────┬────────────────┘
                 │
    ┌────────────▼────────────────┐
    │      Report Agent           │  ← Generates final structured output
    │                             │
    │ Tools:                      │
    │ generate_report             │
    │ format_for_audience         │
    └─────────────────────────────┘
```

### Key Design Decisions

**Why LangGraph:** Explicit state machine — we know exactly what data has been computed at each step. When the clinical agent runs, it's guaranteed the CGM metrics are already in state. Human-in-the-loop checkpoints possible.

**Why RAG for population comparison:** 125 patient profiles are too much to put in context; embed each profile and retrieve the top-k most similar patients to the query patient.

**Why Pydantic everywhere:** LLM outputs are unreliable without validation. Every tool return and every agent output is a typed Pydantic model — the graph can't proceed with malformed data.

**Why Haiku for data tools, Sonnet for clinical reasoning:** Cost optimization. Computing TIR doesn't need intelligence — it's arithmetic. Interpreting whether a patient's CV=42% is concerning given their comorbidities requires reasoning.

---

## 5. Skills Coverage Map

| Skill from Upskill Plan | How It's Covered Here |
|---|---|
| **Tool use / function calling** | 10+ tools across 4 agents — load_patient, compute_metrics, search_similar, interpret_metrics, etc. |
| **Structured outputs (Pydantic)** | PatientProfile, CGMMetrics, ClinicalSummary, PopulationMatch — all typed |
| **RAG + vector DB** | Patient profiles embedded → Chroma → similarity search for cohort comparison |
| **Multi-agent (LangGraph)** | 4-agent graph: Orchestrator → Data + Population → Clinical → Report |
| **Agent memory** | Session memory: once a patient is loaded, metrics stay in state for multi-turn queries |
| **LLM evaluation** | Eval suite: hypoglycemia prediction (binary label available in summary), metric accuracy |
| **Cost optimization** | Haiku for data tools, Sonnet for clinical reasoning, prompt caching for system prompts |
| **Async Python** | Concurrent CGM metric computation across multiple patients |
| **Observability** | LangSmith tracing wired into every node |

---

## 6. Implementation Phases

### Phase 1 — Data Layer (Week 1)
- [ ] Pydantic models for all data types
- [ ] Data loader: parse patient Excel files → typed models
- [ ] CGM metric computation (all ADA metrics)
- [ ] Summary ingestion: clinical labs + demographics
- [ ] Unit tests for metric calculations (verify against known values)

### Phase 2 — Tools (Week 2)
- [ ] `cgm_tools.py`: 6 CGM analysis tools
- [ ] `patient_tools.py`: patient lookup and profile tools
- [ ] `population_tools.py`: RAG indexing + similarity search
- [ ] Build Chroma index over all 125 patient profiles
- [ ] Test all tools as standalone functions

### Phase 3 — Agents (Week 3)
- [ ] Data Agent: loads patient, runs metrics, returns structured state
- [ ] Population Agent: RAG search, cohort statistics
- [ ] Clinical Agent: interprets metrics, flags concerns, medication context
- [ ] Report Agent: final structured report

### Phase 4 — LangGraph Orchestration (Week 4)
- [ ] Define full graph state schema
- [ ] Wire all agents as nodes
- [ ] Add conditional routing (orchestrator decides path)
- [ ] Add session memory (patient persists across turns)
- [ ] Add human-in-the-loop checkpoint before final report
- [ ] LangSmith tracing

### Phase 5 — Evaluation (Week 5)
- [ ] Build eval dataset: 20 patients as golden set
- [ ] Hypoglycemia prediction eval (ground truth label available)
- [ ] Metric accuracy eval (verify TIR/GMI against manual calculation)
- [ ] Clinical concern flagging eval (does agent catch known complications?)
- [ ] LLM-as-judge for report quality
- [ ] Run experiment: Haiku vs. Sonnet for clinical interpretation

### Phase 6 — Polish (Week 6)
- [ ] CLI interface (`python -m diabetes_agent chat`)
- [ ] README with architecture diagram
- [ ] Example outputs / demo
- [ ] Blog post draft

---

## 7. File Structure

```
diabetes_agent/
├── PLAN.md                        ← this file
├── README.md                      ← public-facing, GitHub-ready
├── pyproject.toml                 ← package config, dependencies
├── .env.example                   ← required env vars
│
├── src/
│   └── diabetes_agent/
│       ├── __init__.py
│       ├── config.py              ← paths, model names, clinical thresholds
│       ├── models.py              ← ALL Pydantic models
│       ├── data_loader.py         ← Excel parsing + metric computation
│       │
│       ├── tools/
│       │   ├── __init__.py
│       │   ├── cgm_tools.py       ← TIR, GMI, events, MAGE, variability
│       │   ├── patient_tools.py   ← load patient, get clinical summary
│       │   └── population_tools.py ← RAG search, cohort stats, indexing
│       │
│       ├── agents/
│       │   ├── __init__.py
│       │   ├── prompts.py         ← all system prompts in one place
│       │   ├── data_agent.py      ← data loading + metric computation agent
│       │   ├── clinical_agent.py  ← clinical interpretation agent
│       │   ├── population_agent.py ← RAG + cohort comparison agent
│       │   └── report_agent.py    ← report generation agent
│       │
│       ├── graph.py               ← LangGraph graph definition
│       ├── memory.py              ← session state management
│       └── cli.py                 ← CLI entry point
│
├── evals/
│   ├── golden_set.json            ← 20 patients with expected outputs
│   ├── run_evals.py               ← eval harness
│   └── results/                   ← eval output reports
│
├── tests/
│   ├── test_metrics.py            ← unit tests for CGM metric computation
│   ├── test_tools.py              ← integration tests for tools
│   └── fixtures/                  ← small synthetic CGM files for testing
│
└── notebooks/
    └── data_exploration.ipynb    ← EDA notebook
```

---

## 8. Example Interactions

### Single-patient analysis
```
You: Analyze patient 1001

Agent: Loading patient 1001 (T1DM, 66F, diabetes duration 10 years)...
       Computing CGM metrics over 658 readings (14.8 days)...

       GLYCEMIC CONTROL SUMMARY — Patient 1001
       ─────────────────────────────────────────
       Time in Range (70-180):  62.3%  ⚠ Below target (>70%)
       Time Below Range L1:      8.1%  ✗ Above target (<4%)
       Time Below Range L2:      1.2%  ✗ Above target (<1%)
       Time Above Range L1:     24.1%  ⚠ At limit (<25%)
       GMI:                      8.4%  (HbA1c measured: 115 mmol/mol = 12.8%)
       CV:                       38.2% ⚠ Unstable (target <36%)
       MAGE:                     94.3 mg/dL

       HYPOGLYCEMIA EVENTS: 7 events
       Longest: 75 min (nadir 49 mg/dL) at 2021-07-31 03:14

       CLINICAL CONTEXT:
       Complications: neuropathy, retinopathy, peripheral arterial disease
       Medications: Humulin R + insulin detemir + acarbose
       ⚠ High TBR with neuropathy = impaired hypoglycemia awareness risk
       ⚠ GMI (8.4%) significantly lower than measured HbA1c (12.8%) — 
         possible HbA1c assay interference or very recent improvement

       COHORT COMPARISON: Found 3 similar T1DM patients (age 60-70, 
       duration >8yr). This patient's TIR is at the 23rd percentile.
```

### Population research question
```
You: Which T2DM patients have the highest glycemic variability?

Agent: [queries all 109 T2DM patients, ranks by CV]
       Top 5 by coefficient of variation:
       Patient 2034: CV=58.3%, TIR=41%, on insulin + metformin
       Patient 2071: CV=54.1%, TIR=38%, on CSII pump
       ...
```

### Comparison query
```
You: Compare T1DM vs T2DM hypoglycemia patterns

Agent: [Population Agent queries RAG index, computes cohort stats]
       T1DM (n=16): median TBR=6.2%, 87.5% experienced hypoglycemia
       T2DM (n=109): median TBR=1.1%, 9.2% experienced hypoglycemia
       ...
```

---

## 9. CV / Portfolio Notes

**Repo name:** `diabetes-insight-agent`

**CV line:**
> "Built multi-agent clinical decision support system over real CGM dataset (Shanghai T1DM/T2DM, 125 patients). LangGraph graph with 4 specialized agents: data ingestion, population RAG search, clinical interpretation, report generation. All outputs typed via Pydantic; session memory preserves patient context across turns. Eval suite measures hypoglycemia risk flag recall (83%) and metric accuracy. Stack: Python, LangGraph, Claude API, Chroma, Pydantic."

**Differentiation:** Most LLM portfolio projects use synthetic or toy data. This uses a real published clinical dataset (citable DOI). The CGM metrics are clinically validated (ADA guidelines). The problem is real and the domain knowledge is visible in the design.

---

## 10. Design Decisions & Rationale

This section explains *why* each major architectural choice was made — the tradeoffs considered, the alternatives evaluated, and the reasoning for the final decision. Understanding why a system is designed a certain way is what separates an engineer from someone who followed a tutorial.

---

### 10.1 Why LangGraph (and not a simpler approach)

**The decision:** Use LangGraph as the orchestration framework rather than a raw Anthropic API loop, LangChain chains, CrewAI, or AutoGen.

**The core problem being solved:** When a user asks "analyze patient 1001 and compare to similar patients," the system needs to execute at least four distinct steps in order — load data, find similar patients, interpret clinically, write report. Each step depends on the output of the previous one. The question is: how do you manage that dependency chain reliably?

**Why a raw API loop would fail here:** You could write a while loop that calls the Anthropic API, checks if it used a tool, executes the tool, feeds the result back, and continues until `stop_reason == "end_turn"`. This is fine for simple agents. It breaks down when:
- You need guaranteed state at each step (e.g., clinical interpretation must not proceed unless metrics were successfully computed)
- You want human-in-the-loop (pause the loop and wait for approval)
- You want to resume a failed run from the last successful step
- You want to trace exactly which agent made which decision

LangGraph solves all four. The graph is a state machine — each node reads from typed state, writes to typed state, and only runs when its inputs are ready. If the Data Agent fails, the graph stops at that node; the Clinical Agent never runs on empty data. State is persisted after each node via the checkpointer, so you can replay from any point.

**Why not CrewAI:** CrewAI is opinionated — it has built-in concepts of "crew", "role", "task", "delegation" that map well to simple team-of-agents workflows. But it's much harder to customize routing (you can't easily say "if route='population', skip the Data Agent"). It also doesn't support LangSmith tracing as natively, and its state management is implicit (stored in conversation history) rather than explicit (typed TypedDict). The loss of control over routing was the deciding factor.

**Why not AutoGen:** AutoGen (Microsoft) is research-oriented. It models agents as conversational participants that message each other. This is great for exploratory agent research, but makes it difficult to build a deterministic pipeline where Step 3 always sees the output of Step 2 in a structured form. Its production deployment story (as of 2026) is also weaker than LangGraph's. It's a strong choice for multi-agent research — not the right tool for a data pipeline.

**The cost of LangGraph:** More boilerplate. Defining `GraphState`, wiring nodes, adding edges — it's more code than a raw loop. The payoff is that the system is debuggable, resumable, and extensible. Those properties matter for a portfolio project that you'll be asked to explain in detail during interviews.

---

### 10.2 Why four agents (not one, not seven)

**The decision:** Four specialized agents — Orchestrator, Data Agent, Population Agent, Clinical Agent + Report Agent — rather than a single agent with all tools, or a fine-grained agent per function.

**Why not one agent with all 10 tools?**

A single agent with all tools would work for simple queries. The problems appear at scale:

1. **System prompt bloat.** One agent needs to know when to compute metrics AND when to search similar patients AND how to interpret results clinically AND how to write a report. The system prompt becomes a long list of conflicting instructions. LLMs generally perform worse with overloaded system prompts — the "middle of the document" problem means instructions buried at line 40 are less reliably followed than instructions at line 1.

2. **Context window pollution.** After calling 6 tools in sequence, the conversation history grows long. Every subsequent tool call now costs more tokens. With specialized agents, each agent's context is small and focused.

3. **Can't optimize models per task.** A single-agent design forces you to pick one model for everything. The whole point of using Haiku for data tools (pure arithmetic) and Sonnet for clinical reasoning (nuanced judgment) is that you get better quality at lower cost. That optimization is impossible with one agent.

4. **Harder to evaluate.** When the single agent produces a bad report, you can't tell which step went wrong — the data loading? The retrieval? The interpretation? With four agents, each writing to typed state, you can inspect the intermediate outputs and pinpoint the failure.

**Why not more agents?** You could split further — a separate HypoglycemiaAnalysisAgent, a MedicationContextAgent, a RenalFunctionAgent. Beyond a certain granularity, the overhead of agent coordination (more API calls, more context-passing, more potential for inter-agent misunderstanding) outweighs the specialization benefit. The current four agents map to four genuinely distinct cognitive tasks: *load and compute* (deterministic), *find context* (retrieval), *reason clinically* (inference), *synthesize* (generation). That's a natural split. Anything finer would be premature.

---

### 10.3 Why Chroma for the vector database

**The decision:** Use ChromaDB with a persistent local client rather than Pinecone (managed cloud), pgvector (Postgres extension), Weaviate (self-hosted server), or Qdrant.

**The key constraint:** 125 patients. That's the entire dataset. At this scale, the choice of vector DB has no performance impact — all 125 embeddings fit in RAM on any laptop. The decision is entirely about operational overhead.

| Database | Setup overhead | Cost | Local? | Right for 125 docs? |
|---|---|---|---|---|
| Chroma | pip install, one line | Free | Yes | Yes |
| Pinecone | API key, index config, network calls | $$ | No | Overkill |
| pgvector | Postgres install, migrations | Free | Yes | Overkill |
| Weaviate | Docker container, schema definition | Free | Self-hosted | Overkill |
| Qdrant | Docker container or cloud | Free/$ | Either | Overkill |

Chroma wins on every axis for this scale. `PersistentClient` writes to a local directory (`.chroma/`), survives process restarts, and the query API is identical to what you'd use with Pinecone — so swapping later is a one-line config change.

**The embedding model choice:** Chroma's `DefaultEmbeddingFunction` uses `all-MiniLM-L6-v2` (via sentence-transformers), a 22M-parameter model that runs entirely locally and for free. For 125 patient profiles averaging ~300 tokens each, this is more than sufficient. The profiles are factual (age, HbA1c, complications) not poetic — semantic similarity between them is driven by clinical categories, not subtle language differences that would require GPT-quality embeddings.

**When to upgrade:** If the dataset grows to 10,000+ patients, or if you need multi-tenancy, or if embedding quality becomes the bottleneck (measurable via retrieval accuracy evals), then migrate to Pinecone or Qdrant. The `config.py` `EMBEDDING_MODEL` field and the `_get_chroma_collection()` function are the only two places that need to change.

---

### 10.4 Why the tool design is the way it is

**The decision:** 10 tools, each with a single responsibility, named as verb+noun, with descriptions that explain *when* to call them (not just what they do).

Tools are the critical interface between the LLM and the real world. Bad tool design is the most common cause of agent failures — not the model, not the prompting. Three principles govern the tool design here:

**Principle 1: Single responsibility.** `load_and_compute_metrics` does one thing: load a patient file and compute all CGM metrics. It doesn't also interpret the metrics or find similar patients. When a tool tries to do too much, the LLM has to decide whether to call it in contexts where only part of its output is needed — and it often gets confused. Compare: `analyze_patient_completely()` vs. `load_and_compute_metrics()` + `find_similar_patients()` + `interpret_clinically()`. The second design lets the orchestrator pick exactly what it needs.

**Principle 2: Descriptions explain WHEN, not just WHAT.** Compare these two descriptions:

- Bad: "Load and compute metrics for a patient."
- Good: "Load CGM data for a patient and compute all clinical metrics (TIR, GMI, CV, MAGE, hypoglycemia events). **Use this first for any single-patient analysis.**"

The bold instruction tells the model when to use this tool in a broader workflow. Without that, the model may call tools in the wrong order, or call `find_similar_patients` before calling `load_and_compute_metrics` (which would cause a confusing failure — the population index would be queried but the query patient's profile wouldn't include its own metrics).

**Principle 3: Tools are pure Python, not LLM calls.** Every tool in `tools/` is a plain Python function that reads data, does computation, and returns a dict. No LLM calls inside tools. This means tools are fast (no API latency), cheap (no tokens), fully deterministic, and unit-testable in isolation. The LLM only appears at the agent level (orchestrating *which* tools to call and *what to do with the results*). This is the right separation of concerns.

---

### 10.5 Why Pydantic for everything

**The decision:** Use Pydantic v2 models for all data — CGMReading, CGMMetrics, ClinicalSummary, AgentState, etc. — rather than raw dicts or dataclasses.

Raw dicts are the path of least resistance, and they kill you in production. When an LLM returns `{"tir": "62.3%"}` instead of `{"tir_percent": 62.3}`, a dict-based system either crashes at a KeyError somewhere downstream or silently uses the wrong value. A Pydantic model catches this at parse time, with a clear error message, at the exact boundary where bad data entered.

The specific benefits in this project:

**Type safety in graph state.** `AgentState` is a typed TypedDict. When `node_clinical_agent` reads `state["cgm_metrics"]`, it knows it's getting a dict that was created from `CGMMetrics.model_dump()`. If the Data Agent failed silently and put `None` there, the clinical agent detects it immediately via the conditional check, rather than producing a hallucinated interpretation.

**Free serialization.** `model.model_dump()` → dict → JSON → tool result → LLM context. And back: JSON from LLM → `model.model_validate(data)`. Pydantic handles the round-trip. Without it, you'd write custom serialization logic for every model.

**Self-documenting schemas.** When you look at `CGMMetrics`, you immediately know what the system computes: every field is named, typed, and can carry a description. This is better documentation than any comment or docstring.

**Validator logic.** The `hba1c_percent` field in `ClinicalSummary` is computed from `hba1c_mmol_mol` via a `field_validator`. This conversion formula (the IFCC→NGSP conversion) is clinically important and belongs in the data model, not scattered across the codebase.

---

### 10.6 Why Haiku for data agents, Sonnet for clinical reasoning

**The decision:** Use `claude-haiku-4-5` for the Data Agent and Population Agent, and `claude-sonnet-4-6` for the Clinical Agent, Report Agent, and Orchestrator.

This is *model routing* — one of the most impactful cost optimizations in production LLM systems.

The Data Agent's job: receive a patient ID, call `load_and_compute_metrics(patient_id)`, get back a dict, format it clearly. This requires zero reasoning. The tool does all the computation. Haiku handles this reliably at ~10x lower cost than Sonnet.

The Population Agent's job: call `find_similar_patients(patient_id)` or `cohort_statistics()`, get back structured results, format them. Again, no reasoning — just tool orchestration and formatting. Haiku.

The Clinical Agent's job: look at TIR=38%, TBR-L2=1.2%, neuropathy, and insulin detemir, and decide whether this patient is at risk of hypoglycemia unawareness — a nuanced clinical judgment that depends on understanding what neuropathy does to hypoglycemia perception, what insulin detemir's duration of action is, and why a TBR-L2 of 1.2% exceeds the 1% threshold in a patient who might not feel low glucose. This requires Sonnet.

**The cost math (approximate, as of 2026):**
- Haiku: ~$0.00025/1K input tokens
- Sonnet: ~$0.003/1K input tokens
- A full pipeline run: ~3K tokens through Haiku nodes + ~5K tokens through Sonnet nodes
- Cost per run: ~$0.001 (Haiku) + ~$0.015 (Sonnet) = ~$0.016 total
- Without routing (all Sonnet): ~$0.024 — 50% more expensive for no quality gain on the data nodes

At 1000 runs/month, that's $16 vs $24 — meaningful at scale.

---

### 10.7 Why Chroma's default embeddings (not OpenAI's text-embedding-3-small)

**The decision:** Use ChromaDB's built-in `DefaultEmbeddingFunction` (which wraps `all-MiniLM-L6-v2` locally) rather than calling OpenAI's embedding API.

Three reasons:

1. **No additional API dependency.** The system already requires an Anthropic API key. Adding an OpenAI key just for embeddings adds setup friction and a second billing relationship. A portfolio project should be as easy to run as possible.

2. **The task doesn't need state-of-the-art embeddings.** Patient profile texts are structured clinical summaries: "Patient 1001, T1DM. Age 66, female. Diabetes duration 10 years. HbA1c 12.7%. Microvascular complications: neuropathy, retinopathy..." These are factual, low-ambiguity texts. Semantic similarity between them is driven by shared clinical categories (same diabetes type, similar age, same complications). `all-MiniLM-L6-v2` encodes these categories well. You don't need GPT-quality embeddings to distinguish "66F with T1DM and neuropathy" from "34M with T2DM on metformin."

3. **Easy to upgrade.** The embedding function is isolated in `_get_chroma_collection()`. To switch to `text-embedding-3-small`, you change three lines and rebuild the index. The rest of the codebase is unchanged.

---

### 10.8 Why MemorySaver (in-memory checkpointer) rather than SQLite/Postgres

**The decision:** Use LangGraph's `MemorySaver` for session persistence rather than `SqliteSaver` or a Postgres-backed checkpointer.

`MemorySaver` stores graph state in RAM. It survives within a process but not across restarts. This is a deliberate choice for the current phase:

- For development and demos, this is fine — you restart the CLI, start a new session
- It keeps the setup requirements simple (no database to configure or migrate)
- The LangGraph API for `MemorySaver` vs. `SqliteSaver` is identical — the `config = {"configurable": {"thread_id": session_id}}` pattern works with both

**The upgrade path is one line:**
```python
# Current:
from langgraph.checkpoint.memory import MemorySaver
memory = MemorySaver()

# Production upgrade:
from langgraph.checkpoint.sqlite import SqliteSaver
memory = SqliteSaver.from_conn_string("sessions.db")
```

With `SqliteSaver`, you can ask the user to resume their last session by providing the same `--thread` ID. Patient analyses persist across restarts. This is the right next step before any production deployment.

---

### 10.9 Why the evaluation design is structured this way

**The decision:** Three distinct eval types (metric accuracy, hypoglycemia recall, LLM-as-judge) rather than a single "does it look good" subjective check.

Evals are only useful if they're measuring the right thing. Each eval type here measures a different failure mode:

**Eval 1 — Metric accuracy:** Tests the data layer in complete isolation from the LLM. If TIR is computed wrong, every downstream agent is wrong. This is a deterministic test (pure math) with zero API cost. It's also the most important eval — if this fails, nothing else matters.

**Eval 2 — Hypoglycemia recall:** Tests whether the data-layer correctly captures a clinically meaningful outcome. The ground truth label (`Hypoglycemia (yes/no)`) is in the dataset — it was verified by the clinical team who collected the data. Measuring recall specifically (not just accuracy) is important because false negatives (missing a hypoglycemia event) are clinically dangerous; false positives (flagging a patient who didn't have hypoglycemia) are merely inconvenient. Recall-focused evaluation reflects that clinical asymmetry.

**Eval 3 — LLM-as-judge:** Tests the quality of the clinical interpretation — the part of the system that *cannot* be evaluated deterministically. The judge model (Sonnet) evaluates the output of the data model (Haiku) against a clinical rubric. This catches issues like: the interpretation is factually correct but clinically irrelevant ("the patient's uric acid is 322 µmol/L" — true, but not the most important finding), or the interpretation is missing a critical concern. Using a stronger model as judge is a validated technique (see "Constitutional AI", "Self-RAG", and the broader evals literature).

**What's missing from the evals (acknowledged limitations):**
- No adversarial eval: what happens if the user asks about a patient that doesn't exist?
- No latency eval: the system should respond within some SLA
- No cost eval: a run shouldn't exceed a per-query budget
- No end-to-end accuracy eval: would a clinical expert agree with the report? (requires human annotation)

These are the right evals to add next, in that order.

---

## 11. Alternative Approaches That Would Also Have Worked

These alternatives are not wrong — they represent different points on the tradeoff space. Understanding them is as important as understanding why the current approach was chosen.

---

### Alternative A: Single-Agent ReAct Pattern

**What it looks like:**

```python
# One agent, all 10 tools, single while loop
while response.stop_reason != "end_turn":
    response = client.messages.create(model="claude-sonnet-4-6", tools=ALL_TOOLS, ...)
    execute_tools(response)
```

**Advantages:**
- Much simpler code — 50 lines instead of 500
- Easier to debug (one conversation history, one place to look)
- More flexible — the agent decides its own order of operations rather than following a prescribed graph
- Sufficient for most queries a user would actually ask

**Disadvantages:**
- Can't enforce that metrics are computed before interpretation (the agent might hallucinate metrics if it skips the compute step)
- Can't optimize models per step (everything runs on one model)
- Harder to add human-in-the-loop at a specific point in the pipeline
- Context window grows unboundedly across long multi-tool sessions

**When to use ReAct instead:** If you're building a prototype, if your queries are simple and the tool sequence is short, or if you need to move fast. The multi-agent LangGraph approach is the right evolution once you've validated the ReAct version works. Building the ReAct version first is actually good practice.

---

### Alternative B: CrewAI Multi-Agent

**What it looks like:**

```python
from crewai import Agent, Task, Crew

data_analyst = Agent(role="CGM Data Analyst", tools=[load_metrics, get_timeseries])
clinical_expert = Agent(role="Endocrinologist", tools=[interpret, flag_concerns])
report_writer = Agent(role="Clinical Report Writer")

crew = Crew(agents=[data_analyst, clinical_expert, report_writer],
            tasks=[compute_task, interpret_task, report_task])
crew.kickoff()
```

**Advantages:**
- More concise than LangGraph for sequential pipelines
- Built-in role/task abstractions that map naturally to this use case
- Good documentation, growing ecosystem

**Disadvantages:**
- Less control over routing — conditional edges (if the query is population-level, skip the Data Agent) require workarounds
- State is passed as text between agents, not as typed dicts — a data analyst's output becomes a string that the clinical agent reads, introducing a parsing step with potential for information loss
- LangSmith integration is less native
- As of 2026, LangGraph has stronger adoption in production engineering teams

**When to use CrewAI instead:** If your pipeline is strictly sequential (Agent A always before Agent B always before Agent C), if you prioritize development speed over control, or if the team is more familiar with CrewAI. It's a legitimate choice.

---

### Alternative C: OpenAI Assistants API (or Responses API)

**What it looks like:**

```python
from openai import OpenAI
client = OpenAI()
assistant = client.beta.assistants.create(tools=[...], model="gpt-4o")
thread = client.beta.threads.create()
run = client.beta.threads.runs.create(thread_id=thread.id, assistant_id=assistant.id)
```

**Advantages:**
- OpenAI manages conversation state server-side (no local checkpointer needed)
- Built-in file handling and code interpreter
- Persistent threads across process restarts without any local DB

**Disadvantages:**
- Lock-in to OpenAI's infrastructure — you can't run locally or switch models
- Less control over the execution loop (hard to inject custom logic between tool calls)
- Harder to trace and debug — the thread history is an opaque server object
- Anthropic's tool use API is more explicit and easier to reason about (each tool_use block has a clear ID that maps to a tool_result)
- You've already invested in Anthropic API experience — using that here builds on existing knowledge

**When to use instead:** If you're targeting an OpenAI-first audience, if you want to avoid managing any local state, or if you need the code interpreter tool specifically.

---

### Alternative D: OpenAI embeddings (text-embedding-3-small) for RAG

**What it looks like:**

```python
ef = embedding_functions.OpenAIEmbeddingFunction(api_key=os.environ["OPENAI_API_KEY"], model_name="text-embedding-3-small")
collection = client.get_or_create_collection(name="patients", embedding_function=ef)
```

**Advantages:**
- Higher quality embeddings, especially for nuanced clinical text
- Consistent with a broader "use best-in-class for each component" philosophy

**Disadvantages:**
- Requires an OpenAI API key in addition to the Anthropic key
- Costs money per embedding (small but non-zero)
- For 125 patient profiles at ~300 tokens each, the total embedding cost is ~$0.003 — essentially free, but the dependency is the issue
- `all-MiniLM-L6-v2` is measurably sufficient for this task (see §10.7)

**When to use instead:** If retrieval quality is a bottleneck (measured by retrieval accuracy eval), or if you're already using the OpenAI SDK for other components.

---

### Alternative E: LlamaIndex instead of custom RAG

**What it looks like:**

```python
from llama_index.core import VectorStoreIndex, SimpleDirectoryReader
index = VectorStoreIndex.from_documents(patient_docs)
query_engine = index.as_query_engine()
response = query_engine.query("Find patients similar to 1001 with neuropathy")
```

**Advantages:**
- Less boilerplate for RAG pipelines — ingestion, indexing, and querying in a few lines
- Built-in query transformations, reranking, and hybrid search
- Extensive connector ecosystem

**Disadvantages:**
- Abstractions hide what's happening — harder to explain in an interview
- Less control over the embedding and retrieval logic
- LlamaIndex's abstractions add conceptual overhead when the RAG use case is simple (125 docs)

**When to use instead:** When the RAG pipeline is the core of the system (document Q&A, knowledge base search) rather than a supporting component. For a patient similarity search that runs a few times per session, building it yourself is cleaner and more educational.

---

### Alternative F: Fine-tuned model instead of prompt engineering + RAG

**What it looks like:** Fine-tune Claude or an open-source model (Llama 3, Mistral) on clinical CGM interpretation examples. The model learns to produce clinical reports directly from raw metrics, without needing a rich system prompt or RAG context.

**Advantages:**
- Faster inference (fewer tokens in context)
- Better performance on in-distribution cases (CGM metrics → clinical interpretation)
- No dependency on a complex prompt engineering chain

**Disadvantages:**
- Requires labeled training data: (metrics, clinical_summary) → (interpretation) pairs. We have 125 patients — far too few for reliable fine-tuning (you need at minimum hundreds, ideally thousands, of high-quality examples)
- Training cost, time, and infrastructure complexity
- Fine-tuned models degrade on out-of-distribution inputs in ways that are hard to predict
- Harder to update: new clinical guidelines require re-training, not just updating a system prompt

**When to use instead:** When you have >1000 labeled examples, a stable task definition, and latency/cost requirements that the prompt engineering approach can't meet. Fine-tuning is the right next step *after* you've validated the prompt-based approach works well.

---

## 12. Extensions & Future Work

These are organized from low effort/high value to high effort/high value. Each is a concrete, buildable extension — not a vague "future direction."

---

### Extension 1: Human-in-the-Loop Checkpoint (1–2 days)

**What:** Add a LangGraph `interrupt` before the Report Agent fires. The system shows the user the Clinical Interpretation and asks for approval or feedback before generating the final report.

**Why it matters:** In a real clinical setting, an AI-generated interpretation should never go to a report without clinician review. This also demonstrates a key LangGraph capability (interrupt/resume) that interviewers will ask about.

**How to implement:**

```python
# In graph.py, add an interrupt node:
def node_human_review(state: GraphState) -> GraphState:
    # LangGraph will pause here and return control to the caller
    # The CLI catches the interrupt and prompts the user
    raise NodeInterrupt(
        f"Clinical interpretation ready. Review before generating report:\n\n"
        f"{state['clinical_interpretation']}\n\nApprove? (yes/no/modify)"
    )

# The CLI handles it:
for event in graph.stream(input, config, stream_mode="values"):
    if "__interrupt__" in event:
        feedback = input("Approve interpretation? > ")
        graph.update_state(config, {"human_approved": True, "human_feedback": feedback})
        # Resume:
        for event in graph.stream(None, config, stream_mode="values"):
            ...
```

---

### Extension 2: Parallel Agent Execution (2–3 days)

**What:** Run the Data Agent and Population Agent in parallel (they're independent — neither needs the other's output). This cuts total pipeline latency by roughly 40%.

**Why it matters:** Shows you understand LangGraph's parallel execution and think about production performance, not just correctness.

**How:** Replace the sequential edge `data_agent → population_agent` with a fan-out/fan-in pattern:

```python
# Fan out from orchestrator to both agents simultaneously
builder.add_edge("orchestrator", "data_agent")
builder.add_edge("orchestrator", "population_agent")
# Both write to different state keys; clinical_agent reads both
builder.add_edge("data_agent", "clinical_agent")
builder.add_edge("population_agent", "clinical_agent")
# LangGraph executes data_agent and population_agent concurrently
```

**Tradeoff:** The implementation is slightly more complex because LangGraph needs to wait for both agents before proceeding. The `add_messages` reducer on the `messages` key handles message merging automatically; you'd need to ensure `cgm_metrics` and `population_match` are both populated before `clinical_agent` reads them.

---

### Extension 3: MCP Server (1 week)

**What:** Expose the 10 tools as an MCP (Model Context Protocol) server, making them callable from Claude Desktop or any MCP-compatible client without running the CLI.

**Why it matters:** This is Project 4 from the upskill plan — you get two portfolio projects for the price of one, since all the tool logic is already written. MCP is Anthropic's bet on the standard for tool interoperability; being an early server author is visible in the ecosystem.

**How:**

```python
# mcp_server.py
from mcp import FastMCP
from diabetes_agent.tools.cgm_tools import tool_load_and_compute_metrics
from diabetes_agent.tools.population_tools import tool_find_similar_patients

mcp = FastMCP("diabetes-insight")

@mcp.tool()
def analyze_patient(patient_id: str) -> dict:
    """Load and compute all CGM metrics for a diabetes patient."""
    return tool_load_and_compute_metrics(patient_id)

@mcp.tool()
def find_similar_patients(patient_id: str, top_k: int = 5) -> dict:
    """Find the most clinically similar patients to a given patient."""
    return tool_find_similar_patients(patient_id, top_k)

if __name__ == "__main__":
    mcp.run()
```

Add to `~/.claude/claude_desktop_config.json`:
```json
{
  "mcpServers": {
    "diabetes-insight": {
      "command": "python",
      "args": ["/path/to/mcp_server.py"]
    }
  }
}
```

Now Claude Desktop can analyze your patient data just by asking: "Analyze patient 1001."

---

### Extension 4: Streaming CLI Output (2–3 days)

**What:** Stream the report token-by-token as the Report Agent generates it, instead of waiting for the full response. Users see text appearing live rather than a 5-second pause followed by a wall of text.

**Why it matters:** Streaming is table stakes for any user-facing LLM application. It demonstrates knowledge of the Anthropic streaming API.

**How:** Replace `client.messages.create(...)` with `client.messages.stream(...)` in `node_report_agent`:

```python
with client.messages.stream(
    model=CLINICAL_MODEL,
    max_tokens=3000,
    system=REPORT_AGENT_SYSTEM,
    messages=[{"role": "user", "content": prompt}],
) as stream:
    report = ""
    for text in stream.text_stream:
        print(text, end="", flush=True)
        report += text
```

For LangGraph, use `graph.stream()` instead of `graph.invoke()` to stream events from each node as they complete.

---

### Extension 5: Longitudinal Patient Tracking (1 week)

**What:** Several patients in the dataset have multiple visits (same patient, multiple Excel files from different dates). Build a longitudinal view: how did this patient's TIR, GMI, and hypoglycemia rate change between visits?

**Why it matters:** Time-series reasoning across multiple clinical encounters is a harder and more realistic problem than single-visit analysis. It demonstrates you understand how clinical data actually accumulates.

**How:** The file naming convention is `{patient_num}_{visit_num}_{date}.xlsx`. The `list_all_patients()` function currently treats each file as a separate patient. Modify it to group by `patient_num` and return a list of visits:

```python
def list_patient_visits(patient_num: str) -> list[dict]:
    """Return all visits for a patient, sorted by date."""
    all_files = glob.glob(str(T2DM_DIR / f"{patient_num}_*.xl*"))
    visits = []
    for f in sorted(all_files):
        parts = Path(f).stem.split("_")
        visits.append({"file": f, "visit_num": parts[1], "date": parts[2]})
    return visits
```

Then add a `tool_longitudinal_analysis(patient_num)` that computes metrics for each visit and returns a trend table.

---

### Extension 6: Hypoglycemia Risk Prediction (1–2 weeks)

**What:** Train a simple ML model (logistic regression or random forest) using the clinical summary features (HbA1c, diabetes duration, insulin type, eGFR, complications) to predict the `Hypoglycemia (yes/no)` label. Integrate the model's probability output as a tool: `predict_hypo_risk(patient_id) → float`.

**Why it matters:** Combines traditional ML with the agentic system. The agent can say: "Based on this patient's clinical profile, our risk model estimates a 73% probability of hypoglycemia — here's why." This demonstrates you can integrate ML artifacts into an LLM pipeline, not just prompt-engineer.

**How:** Train the model in a notebook (`notebooks/train_risk_model.ipynb`), save with `joblib`, load in a new tool:

```python
import joblib

_risk_model = None

def tool_predict_hypo_risk(patient_id: str) -> dict:
    global _risk_model
    if _risk_model is None:
        _risk_model = joblib.load("models/hypo_risk_model.pkl")
    
    clinical = load_clinical_summary(patient_id, ...)
    features = extract_features(clinical)
    prob = _risk_model.predict_proba([features])[0][1]
    
    return {"patient_id": patient_id, "hypo_risk_probability": round(prob, 3), "risk_level": "high" if prob > 0.6 else "moderate" if prob > 0.3 else "low"}
```

**Caveat:** n=125 is small for an ML model, and T1DM/T2DM have very different base rates. Train separate models per diabetes type, use cross-validation, and report confidence intervals — not just a point estimate.

---

### Extension 7: Expanded Evaluation Suite (1 week)

**What:** Extend the eval harness with three additional eval types currently missing:

**7a. Adversarial/robustness eval:** Test the system's behavior when given invalid inputs:
- Non-existent patient ID → should return clear error, not hallucinate a patient
- Ambiguous patient ID → should ask for clarification, not guess
- Population query with n=1 subgroup → should note insufficient sample size

**7b. Cost and latency eval:** Each pipeline run should log:
- Total tokens used (input + output) per agent
- Latency per node
- Total cost estimate
- Alert if a run exceeds thresholds (e.g., >$0.05/query or >30 seconds)

```python
def eval_pipeline_cost_and_latency(patient_ids: list[str]) -> dict:
    """Run the full pipeline on each patient and measure cost/latency."""
    ...
```

**7c. Clinical accuracy eval (requires expert annotation):** The current evals don't measure whether a clinician would agree with the interpretation. The gold standard would be: show the interpretation to a clinical expert, ask them to rate accuracy on a 1-5 scale. This is expensive but gives you a number you can put on your CV: "clinical interpretation rated 4.2/5 by domain expert."

---

### Extension 8: Web API + Frontend (1–2 weeks)

**What:** Wrap the graph in a FastAPI server and build a minimal web frontend (or use Gradio/Streamlit for speed) so the system can be demonstrated without a terminal.

**Why it matters:** Interviewers who aren't ML engineers can't easily evaluate a CLI tool. A web UI with a search box and a formatted patient report is immediately impressive to non-technical stakeholders.

**How:**

```python
# api.py
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from .graph import get_graph

app = FastAPI()

@app.post("/analyze/{patient_id}")
async def analyze(patient_id: str):
    graph = get_graph()
    result = graph.invoke(
        {"messages": [{"role": "user", "content": f"Analyze patient {patient_id}"}], "errors": []},
        config={"configurable": {"thread_id": patient_id}},
    )
    return {"report": result.get("final_report"), "metrics": result.get("cgm_metrics")}
```

For the frontend, a 50-line Streamlit app would be sufficient for a portfolio demo.

---

### Extension 9: LangSmith Tracing Integration (1–2 days)

**What:** Enable full tracing of every LangGraph node, every LLM call, and every tool invocation using LangSmith. Set `LANGCHAIN_TRACING_V2=true` in `.env` and LangGraph does the rest automatically.

**Why it matters:** LangSmith tracing is what separates a production-grade agent from a script. You can see: which prompt produced a bad response? Which tool call took 8 seconds? Where did the agent go off-track? This is the observability layer the upskill plan specifically called out.

**What you get for free:**
- A URL to share a specific run's trace with anyone (great for showing during interviews)
- Token-level cost breakdown per node
- Latency waterfall diagram
- Side-by-side comparisons between runs (before/after a prompt change)

**The `.env` setup:**
```
LANGCHAIN_TRACING_V2=true
LANGCHAIN_API_KEY=your_langsmith_key
LANGCHAIN_PROJECT=diabetes-agent
```

No code changes required — LangGraph auto-detects the environment variables.

---

### Extension 10: Prompt Caching (1 day)

**What:** Enable Anthropic's prompt caching on the large, stable system prompts (all five are >100 tokens and never change between requests) to reduce cost on repeated calls.

**Why it matters:** Prompt caching reduces cost by up to 90% on cached tokens. The clinical system prompts (100–200 tokens) and the patient profiles injected into the clinical agent's context are both cacheable. This is one of the highest-leverage optimizations for a production agent.

**How:**

```python
# In each agent call, mark the system prompt as cacheable:
response = client.messages.create(
    model=CLINICAL_MODEL,
    max_tokens=2048,
    system=[
        {
            "type": "text",
            "text": CLINICAL_AGENT_SYSTEM,
            "cache_control": {"type": "ephemeral"}  # ← this line enables caching
        }
    ],
    messages=messages,
)
```

The `ephemeral` cache has a 5-minute TTL. Since multiple patients are often analyzed in one session, the system prompt cache will be warm for most calls after the first.

---

### Extension 11: Synthetic Data Augmentation for Evals (3–4 days)

**What:** Generate synthetic CGM traces with known properties to expand the eval set beyond the 125 real patients. For example: generate a trace with TIR=60% ± 2%, exactly 3 hypoglycemia events of 30 minutes each, CV=40%, and verify the system catches all three events and correctly flags the CV as unstable.

**Why it matters:** Real clinical data gives you ground truth for the outcome (Hypoglycemia yes/no) but not for intermediate metrics (you can't "verify" TIR against a ground truth because TIR IS computed from the data). Synthetic data lets you test edge cases that may never appear in a 125-patient dataset: a patient with exactly 1% TBR-L2 (right at the threshold), a patient with a single 3-hour hyperglycemic excursion, a patient with perfectly stable glucose (CV=0%).

**How:**

```python
def generate_synthetic_cgm(
    n_days: int = 7,
    target_tir: float = 70.0,
    n_hypo_events: int = 2,
    hypo_duration_minutes: int = 30,
    target_cv: float = 30.0,
) -> list[CGMReading]:
    """Generate a synthetic CGM trace with specified properties."""
    ...
```

This also lets you test the MAGE calculation — which is the hardest metric to verify manually — by generating traces with known excursion patterns.

---

## 13. What This System Is Not (Known Limitations)

Intellectual honesty about limitations is a sign of engineering maturity. These should be stated clearly in any presentation of this work.

**Not a clinical tool.** This system is for demonstration and research purposes only. It has not been validated against clinical standards for patient safety. No medical decisions should be made based on its outputs.

**Small dataset, limited generalizability.** 125 patients from one hospital in Shanghai. The population similarity search reflects this cohort's demographics, not the global diabetes population. A model or insight that works here may not generalize.

**No longitudinal modeling.** CGM data is a time series, but most of the metrics reduce it to summary statistics (TIR is just a percentage). A proper longitudinal model would track glucose patterns over weeks and months — this system looks at each monitoring episode independently.

**RAG retrieval is not validated.** The similar-patient search returns plausible results but has not been validated by a clinician. Two patients can be "similar" in embedding space without being clinically comparable.

**Medication interpretation is approximate.** The clinical agent infers medication context from free-text strings (e.g., "Humulin R, insulin detemir, acarbose"). It doesn't have access to a structured drug database, dosing information, or pharmacokinetic models.

**Hallucination without grounding.** The Clinical Agent may generate plausible-sounding interpretations that match training-data priors about diabetes rather than reasoning from the specific numeric values in front of it. This is documented as a systematic failure mode in the HEARTS benchmark (see §14).

---

## 14. Ideas Borrowed from HEARTS Benchmark

**Reference:** *HEARTS: Benchmarking LLM Reasoning on Health Time Series* (Yang et al., 2026)  
arXiv: 2603.06638 | Dataset: huggingface.co/datasets/yang-ai-lab/HEARTS | Code: github.com/yang-ai-lab/HEARTS

HEARTS is a benchmark that evaluates 14 LLMs across 110 tasks on 16 real health time-series datasets, including CGMacros (CGM + Heart Rate). Its findings are directly relevant to this project — they both validate some design choices and expose gaps in the current implementation. This section documents what can be borrowed and how.

---

### 14.1 The Four-Level Task Taxonomy

HEARTS organizes health time-series tasks into a cognitive hierarchy:

| Level | Description | Complexity |
|---|---|---|
| **Perception** | Read values, compute statistics, extract features | Lowest — LLMs score 0.93 best |
| **Inference** | Event detection, classification, subject profiling | Medium — LLMs score 0.45 best |
| **Generation** | Forecasting, imputation, cross-modal translation | Medium — LLMs score 0.68 best |
| **Deduction** | Temporal ordering, trajectory analysis, causal chains | Highest — LLMs score 0.52 best |

**Key finding:** LLMs are decent at Perception but fail badly at anything requiring multi-step temporal reasoning (Inference, Deduction). General reasoning ability (e.g., MMLU score) has **weak correlation** with health time-series performance — strong GPT-4 scores do not transfer to CGM analysis.

**Application to this project:** Our entire current eval suite tests only Perception-level tasks (is TIR computed correctly?). We are measuring where LLMs already succeed and ignoring where they fail. The expanded eval suite in §14.4 uses this taxonomy to build a proper four-level harness.

---

### 14.2 CodeAct Framework — Critical Architecture Finding

**What it is:** Instead of serializing a time series as a JSON array and passing it to the LLM (which fails at long sequences due to context limits and attention dilution), CodeAct lets the LLM *write Python code* that processes the data, executes it in a sandbox, and then interprets the result. The LLM never sees the raw 1,500-row array — it writes `df.groupby(df['Date'].dt.hour)['cgm'].mean()` and sees the 24-row summary.

**Why it matters here:** Our Data Agent currently serializes up to 100 sampled CGM readings as JSON (the `max_points=100` cap in `tool_get_cgm_timeseries`). For a patient with 1,500 readings over 10 days, we discard 93% of the data before the LLM sees it. The pre-computed metrics (TIR, GMI) partially compensate, but they are lossy summaries that miss temporal structure: nocturnal hypoglycemia clustering, post-meal excursion shapes, time-of-day glucose rhythms, meal-dose response patterns.

**HEARTS finding:** Performance degrades monotonically as sequence length increases. Passing raw long sequences to LLMs is reliably worse than using CodeAct, which avoids the context window problem while preserving full data access.

**Proposed implementation:** Add a `tool_run_analysis_code` tool that lets the Clinical Agent write and execute pandas/numpy code against the full patient DataFrame:

```python
def tool_run_analysis_code(patient_id: str, code: str) -> dict:
    """
    Execute Python code against the patient's full CGM DataFrame.
    The DataFrame `df` has columns: Date (datetime), cgm_mgdl, cbg_mgdl,
    dietary_intake, insulin_sc_units, csii_bolus_units, csii_basal_rate.
    Any variable named `result` is returned. Print statements are captured.
    
    Use this for analyses not covered by existing tools:
    - Time-of-day glucose patterns
    - Post-meal excursion analysis  
    - Insulin-glucose lag analysis
    - Nocturnal vs. diurnal comparison
    """
    import io, contextlib, traceback
    df = load_patient_as_dataframe(patient_id)
    local_vars = {"df": df, "pd": pd, "np": np}
    stdout_buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(stdout_buf):
            exec(code, local_vars)
        return {
            "output": stdout_buf.getvalue(),
            "result": local_vars.get("result"),
            "error": None,
        }
    except Exception as e:
        return {"output": "", "result": None, "error": traceback.format_exc()}
```

This changes the agent from a consumer of pre-computed statistics into a programmer that can compute anything — the same power as a human analyst with a pandas notebook.

**Safety note:** The `exec` sandbox should be restricted in production (no file I/O, no network access, memory and time limits). For portfolio purposes, the pattern is what matters.

---

### 14.3 Revised Metrics: sMAPE and IoU

**Current problem:** Eval 1 uses binary pass/fail for metric accuracy (did TIR match to 1 decimal place?). Eval 2 uses binary recall for hypoglycemia (did the agent flag the event?). Both metrics are too coarse.

**What HEARTS uses:**

**sMAPE** (Symmetric Mean Absolute Percentage Error) for continuous predictions:
```
sMAPE = (|predicted - actual|) / ((|predicted| + |actual|) / 2) × 100
```
Better than % error because it's symmetric and handles near-zero values gracefully. Replace the binary accuracy check in Eval 1 with sMAPE. Reporting "average sMAPE of 2.1% across CGM metrics" is more informative than "87% of tests passed."

**IoU** (Intersection over Union) for event localization:
```
IoU = |predicted_window ∩ true_window| / |predicted_window ∪ true_window|
```
For hypoglycemia event detection, IoU measures not just *whether* the agent found an event, but *how accurately it located the start and end times*. A 3-hour nocturnal episode identified at 2am vs. 4am has IoU=0.5 — that's clinically meaningful and currently invisible to our binary metric.

```python
def iou_event(pred: GlycemicEvent, truth: GlycemicEvent) -> float:
    inter_start = max(pred.start, truth.start)
    inter_end = min(pred.end, truth.end)
    intersection = max(0.0, (inter_end - inter_start).total_seconds())
    union_start = min(pred.start, truth.start)
    union_end = max(pred.end, truth.end)
    union = (union_end - union_start).total_seconds()
    return intersection / union if union > 0 else 0.0
```

---

### 14.4 Expanded Eval Suite Using the Four-Level Taxonomy

Applying HEARTS's taxonomy to this project produces a principled 9-task eval suite with ground truth available for all tasks:

| # | Level | Task | Ground Truth | Metric |
|---|---|---|---|---|
| 1 | Perception | TIR / TBR / TAR calculation | Mathematical (exact) | sMAPE |
| 2 | Perception | GMI and CV computation | Mathematical (exact) | sMAPE |
| 3 | Inference | Hypoglycemia event timing | Data layer (timestamps) | IoU |
| 4 | Inference | Classify T1DM vs T2DM from CGM trace alone | Summary file | Accuracy |
| 5 | Inference | Predict hypoglycemia outcome (yes/no) | Summary file | Recall + F1 |
| 6 | Generation | Impute masked CGM segments | Mask real data, reveal for scoring | sMAPE |
| 7 | Generation | Predict measured HbA1c from CGM alone | Summary file HbA1c | sMAPE |
| 8 | Deduction | Identify post-meal vs. fasting glucose window | Dietary intake column | Accuracy |
| 9 | Deduction | Given two monitoring periods, which had better control? | Construct from data | Accuracy |

Tasks 4, 7, and 9 are the most novel — nothing in the current eval suite comes close. Task 4 (diabetes type classification from CGM alone) directly tests whether the Clinical Agent reasons from the time series or retrieves priors. Task 7 (HbA1c prediction) tests the Generation capability HEARTS identifies as a key gap.

---

### 14.5 Subject Profiling — A New Experiment Type

**What it is in HEARTS:** Predict patient demographics or characteristics from time-series patterns alone, without access to the clinical labels.

**The experiment for our project:**

*Condition A (current):* Clinical Agent receives full context — CGM metrics + clinical summary (age, complications, HbA1c, medications).

*Condition B (blinded):* Clinical Agent receives only CGM metrics. No clinical labels. Question: can it correctly infer diabetes type? Insulin-dependence? Presence of neuropathy?

**Why this is scientifically interesting:** If the agent performs similarly in both conditions, it's not actually reasoning from the time series — it's pattern-matching to training data priors about diabetes. If it performs worse in Condition B, we've measured how much clinical context contributes to interpretation quality. If it performs *better* in some tasks in Condition B, we've found something surprising.

**Hypotheses based on HEARTS findings:**
- T1DM vs T2DM classification from CGM alone: expected accuracy 70–80% (T1DM tends to have higher CV, more severe hypoglycemia, insulin usage patterns visible in CSII columns)
- Insulin dependence: expected accuracy >85% (CSII columns are present/absent)
- Neuropathy: expected accuracy ~60% (weak CGM signal — neuropathy affects hypoglycemia awareness but may not create a distinct glucose pattern)

This experiment would produce a result worth writing up — either as a blog post or a short arxiv preprint.

---

### 14.6 The Heuristic Reliance Problem — Prompt Redesign

**HEARTS finding:** LLMs frequently generate plausible-sounding interpretations that match training-data priors rather than reasoning from the actual numbers. In Generation and Deduction tasks, simple strategies dominate: copy-paste with noise, linear interpolation, statistical averaging. This is documented as a systematic failure mode across all 14 models evaluated.

**Why this matters for the Clinical Agent:** When the system prompt says "You are a clinical endocrinologist" and the agent sees "T1DM, 66F, neuropathy, retinopathy, duration 10 years," it can generate a textbook-level interpretation of elderly T1DM without ever engaging with the specific TIR=38%, TBR-L2=1.2%, MAGE=83 mg/dL values. The output looks correct but is not grounded in this patient's actual data.

**Proposed prompt fix — add an explicit grounding requirement to `CLINICAL_AGENT_SYSTEM`:**

```
GROUNDING REQUIREMENT: Every clinical claim in your interpretation must cite 
a specific numeric value from the data provided. Format citations as 
[metric=value], e.g., [TBR-L2=1.2%] or [MAGE=83 mg/dL].

Do NOT make claims based on general knowledge about the patient's demographic 
or diabetes type. If you cannot ground a claim in the provided metrics, 
do not make it — flag it as "insufficient data to assess."

Example of grounded claim: "This patient is at elevated hypoglycemia awareness 
risk [TBR-L2=1.2% > 1% threshold] combined with documented neuropathy — a 
combination that impairs the autonomic response to hypoglycemia."

Example of ungrounded claim (do not do this): "Elderly T1DM patients with 
long disease duration are prone to hypoglycemia unawareness." (Too generic — 
this says nothing specific about this patient's glucose pattern.)
```

**Extend the LLM-as-judge eval to check grounding:** Count the number of ungrounded claims in each interpretation. A high rate of ungrounded claims is a red flag even if the interpretation sounds correct.

---

### 14.7 Naive Baselines in All Evals

**HEARTS finding:** Always report naive baselines alongside model performance. Without them, it's impossible to judge whether the agent adds any value.

**Application:** Add a `NaiveBaseline` to every eval in the harness:

| Eval | Naive Baseline | Why It Matters |
|---|---|---|
| TIR accuracy | Mean TIR across all patients | If agent says "70%" for every patient, sMAPE against mean baseline |
| Hypoglycemia recall (T2DM) | Always predict "no hypoglycemia" | 90.8% accuracy — agent must beat this |
| Hypoglycemia recall (T1DM) | Always predict "yes hypoglycemia" | 87.5% accuracy — agent must beat this |
| T1DM vs T2DM classification | Random (50%) or majority class (87%) | Easy baseline but sets the floor |
| HbA1c prediction | GMI formula (3.31 + 0.02392 × mean glucose) | The formula IS the established baseline |

The HbA1c prediction baseline is particularly interesting: the GMI formula is the clinically established predictor. If the LLM can't beat the formula, it adds no value for this task. If it can beat it (perhaps by reasoning about HbA1c assay interference or recent glucose improvement), that's a genuine finding.

---

### 14.8 CGMacros Dataset — Adding a Second Modality

**What HEARTS includes:** CGMacros — 2,333 samples with CGM + Heart Rate at per-minute frequency.

**Why it extends this project:** Heart rate adds a second physiological modality that creates richer cross-modal reasoning tasks:

- *Exercise detection:* Elevated HR + rapid glucose decline → likely exercise-induced hypoglycemia (different treatment implication than dietary-induced)
- *Stress response:* Elevated HR + glucose rise without meal → cortisol-mediated hyperglycemia
- *Hypoglycemia autonomic response:* Glucose <70 + elevated HR → classic sympathoadrenal activation

None of these inferences are possible from CGM alone. Multi-modal reasoning is exactly the direction HEARTS suggests the field needs to move.

**What to build:** A `load_cgmmacros_patient()` data loader + a `tool_analyze_cgm_hr_correlation()` tool. The Population Agent would then be able to search across both cohorts. The CGMacros dataset is available on HuggingFace: `yang-ai-lab/HEARTS`.

---

### 14.9 Signal Imputation — Data Quality Tool

**What HEARTS does:** Frames missing-data recovery as a Generation task — fill a masked segment of a time series.

**Application:** Our data loader silently drops NaN readings. This hides a critical data quality issue: if a patient's sensor disconnected for 4 hours overnight, TIR is computed only on the readings that exist — potentially overestimating TIR (if the missing period was hyperglycemic) or underestimating it (if the patient was sleeping with stable glucose). ADA guidelines recommend ≥70% CGM coverage for reliable TIR interpretation.

**Tools to add:**

```python
def tool_assess_data_quality(patient_id: str) -> dict:
    """Report CGM coverage and flag gaps. Essential before interpreting TIR."""
    readings = load_patient_cgm(patient_id)
    expected = (readings[-1].timestamp - readings[0].timestamp).total_seconds() / (15 * 60)
    actual = sum(1 for r in readings if r.cgm_mgdl is not None)
    coverage = actual / expected * 100
    return {
        "coverage_percent": round(coverage, 1),
        "sufficient_for_tir": coverage >= 70.0,  # ADA threshold
        "n_gaps": int(expected - actual),
        "warning": None if coverage >= 70 else f"Only {coverage:.0f}% coverage — TIR may be unreliable",
    }
```

For short gaps (<30 min), linear interpolation is clinically appropriate (CGM sensors do this internally). For longer gaps, flag and note the uncertainty on TIR.

---

### 14.10 "Living Ecosystem" Eval Architecture

**What HEARTS does:** Uses abstract base classes (`ExperimentBase`, `AgentBase`) so new eval tasks and new models can be added independently without touching existing code.

**Application:** Refactor `evals/run_evals.py` from a flat script into a class hierarchy:

```python
# evals/base.py
from abc import ABC, abstractmethod

class DiabetesEval(ABC):
    name: str                   # e.g. "tir_smape"
    level: str                  # "perception", "inference", "generation", "deduction"
    metric: str                 # "smape", "iou", "accuracy", "llm_judge"
    
    @abstractmethod
    def get_test_cases(self) -> list[dict]:
        """Return list of {patient_id, expected, ...} dicts."""
        ...
    
    @abstractmethod
    def run_case(self, case: dict) -> dict:
        """Run a single test case; return {predicted, expected, score}."""
        ...
    
    @abstractmethod
    def aggregate(self, results: list[dict]) -> dict:
        """Compute summary metrics across all cases."""
        ...

class TIRSmapeEval(DiabetesEval):
    name = "tir_smape"
    level = "perception"
    metric = "smape"
    ...

class HypoglycemiaIoUEval(DiabetesEval):
    name = "hypo_iou"
    level = "inference"
    metric = "iou"
    ...
```

Runner:
```python
# evals/run_evals.py
EVAL_SUITE = [TIRSmapeEval(), HypoglycemiaIoUEval(), SubjectProfilingEval(), ...]

for eval in EVAL_SUITE:
    results = [eval.run_case(c) for c in eval.get_test_cases()]
    print(f"[{eval.level}] {eval.name}: {eval.aggregate(results)}")
```

New evals are self-contained classes. Adding a task means creating a new file — existing evals are never touched.

---

### 14.11 Implementation Priority

| Idea | Effort | Impact | Do When |
|---|---|---|---|
| sMAPE + IoU metrics | 1 day | High — better eval signal | Immediately |
| Naive baselines in evals | 1 day | High — intellectual honesty | Immediately |
| Grounding requirement in Clinical Agent prompt | 2 hours | High — prevents hallucination | Immediately |
| Data quality / coverage tool | 2 days | Medium — data integrity | Week 1 |
| Eval harness refactor to class hierarchy | 3 days | Medium — extensibility | Week 1–2 |
| CodeAct code-interpreter tool | 1 week | High — removes 93% data loss | Week 2–3 |
| Subject profiling experiment | 1 week | Very high — publishable | Week 3–4 |
| HbA1c prediction from CGM (Generation eval) | 3 days | Medium — novel eval | Week 3–4 |
| T1DM vs T2DM classification from CGM alone | 2 days | Medium — interesting finding | Week 3–4 |
| CGMacros dataset integration | 2 weeks | High — multi-modal | Month 2 |

**Hallucination risk in clinical interpretation.** Even Sonnet 4.6 can hallucinate clinical claims. The eval suite catches known failure modes but not unknown ones. Any clinical interpretation from this system should be treated as a draft for expert review, not a final assessment.

---

## 15. Code Review & Bug Fixes (2026-05-30)

A full audit of all source files was conducted. This section documents every issue found, the root cause, and the fix applied. All 18 tests pass after these changes.

---

### 15.1 Bug Fixes (Functional Errors)

#### BUG 1 — `_detect_events()`: Events at end of trace silently dropped
**File:** `data_loader.py`  
**Severity:** High — produces wrong hypoglycemia event counts for patients whose last readings are below threshold.

**Root cause:** The event-close logic only fired on `elif not condition and in_event`. If the reading sequence ended while still inside an event (e.g., the last 3 readings are all below 70 mg/dL), `in_event` was still `True` when the loop exited, and the event was never appended.

**Impact:** Patient 1001 has 658 readings. If any monitoring period ends during a hypoglycemia episode — common in hospital inpatients whose sensors are removed mid-episode — the event count is undercounted. This directly affects `had_hypoglycemia` prediction accuracy in the evals.

**Fix:** Added a post-loop block that closes any open event using `timestamps[-1]` as the end time, subject to the same minimum-duration filter.

**Tests added:** `TestEndOfDataEvents` — 3 new tests: hypo at end, hyper at end, entire trace hypoglycemic.

---

#### BUG 2 — `node_population_agent()`: Wrong message used in multi-turn sessions
**File:** `graph.py`  
**Severity:** Medium — produces nonsensical population queries on second and subsequent turns.

**Root cause:** On pure population queries (no patient ID), the node used `state["messages"][0]["content"]` — the first message ever stored in the thread. With `MemorySaver`, messages accumulate across invocations. On a second query in the same session, `messages[0]` was the first query, not the current one.

**Fix:** Replaced with `_last_user_message(state)` — a helper that walks the message list in reverse to find the most recent message with `role == "user"` and `content` as a string.

---

#### BUG 3 — `tool_cohort_statistics()`: Crash on non-numeric column values
**File:** `population_tools.py`  
**Severity:** Medium — the function crashes if any patient has "/" or "--" in their Age or HbA1c fields (which the dataset contains).

**Root cause:** `.mean()`, `.min()`, `.max()` called directly on columns that may contain string sentinels. `dropna()` does not filter strings — only `NaN` values.

**Fix:** Wrapped all numeric column operations with `pd.to_numeric(series, errors="coerce").dropna()` before calling aggregation functions.

---

#### BUG 4 — `tool_find_similar_patients()`: Negative similarity scores
**File:** `population_tools.py`  
**Severity:** Low in practice, correctness issue.

**Root cause:** ChromaDB's cosine space returns distances in `[0, 2]` (not `[0, 1]`). For two vectors with cosine similarity < 0 (opposite directions), the distance exceeds 1, so `similarity = 1.0 - dist` produces negative values like `-0.3`. This is reported to the LLM as a similarity score, which confuses interpretation.

**Fix:** Changed to `similarity = max(0.0, 1.0 - dist)`, clamping to `[0, 1]`. For patient profiles — which are always factually similar to each other in some respects — distances rarely exceed 1, but the clamp ensures correctness in all cases.

---

#### BUG 5 — `evals/run_evals.py`: Output path relative to CWD
**File:** `evals/run_evals.py`  
**Severity:** Low — evals fail to save results if run from any directory other than project root.

**Root cause:** `Path("evals/results").mkdir()` is relative to the current working directory. Running `python evals/run_evals.py` from the project root works, but `python /path/to/run_evals.py` from anywhere else creates or fails to create a directory in the wrong location.

**Fix:** `RESULTS_DIR = Path(__file__).parent / "results"` — always resolves relative to the script file itself, regardless of CWD. `run_all_evals()` also now accepts an optional `output_file` parameter.

---

### 15.2 Performance Fixes

#### PERF 1 — Summary Excel files re-read on every `load_clinical_summary()` call
**File:** `data_loader.py`  
**Severity:** High — during `tool_build_population_index()`, `load_clinical_summary` is called once per patient (125 calls). Without caching, this means 125 Excel file reads for just the T2DM summary, which is read for every T2DM patient.

**Fix:** Added `_summary_cache: dict[str, pd.DataFrame] = {}` at module level. `_get_summary_df(diabetes_type)` loads the DataFrame once on first access and returns the cached copy on all subsequent calls. This reduces 125 disk reads to 1 per diabetes type.

---

#### PERF 2 — Patient CGM files re-parsed on every `load_patient_cgm()` call
**File:** `data_loader.py`  
**Severity:** High — `tool_rank_patients_by_metric` calls `load_patient_cgm` for every patient. Without caching, ranking by TIR across 125 patients requires 125 Excel parses, each taking ~0.1–0.3 seconds. Total: 12–37 seconds of disk I/O.

**Fix:** Added `@lru_cache(maxsize=256)` to `load_patient_cgm`. The file path is the cache key. After the first parse, subsequent calls return the cached list of `CGMReading` objects. Ranking now requires one initial parse per patient; repeat rankings are free.

---

#### PERF 3 — `list_all_patients()` re-runs `glob` on every call
**File:** `data_loader.py`  
**Severity:** Medium — called in many places including inside loops.

**Fix:** Added `@lru_cache(maxsize=1)` to `list_all_patients()`. The glob is run once; the dict is cached for the process lifetime.

---

#### PERF 4 — `_get_chroma_collection()` creates new `PersistentClient` on every call
**File:** `population_tools.py`  
**Severity:** Medium — creating a `PersistentClient` acquires a file lock and initialises the HNSW index on every call. With multiple tool calls per agent turn, this happens repeatedly.

**Fix:** Changed `_chroma_collection` to a module-level `None` sentinel, initialized lazily on first call and reused thereafter.

---

#### PERF 5 — `tool_build_population_index()` calls `load_clinical_summary` twice per patient
**File:** `population_tools.py`  
**Severity:** Medium — the original code called `_build_patient_profile_text(patient_id, ...)` (which internally calls `load_clinical_summary`) and then immediately called `load_clinical_summary` again for the Chroma metadata dict.

**Fix:** `load_clinical_summary` is now called once and the result passed directly into `_build_patient_profile_text(patient_id, diabetes_type, clinical=clinical)` via a new optional `clinical` parameter. Halves the number of clinical data fetches during index construction.

---

### 15.3 Dead Code Removed

| Item | File | Reason |
|---|---|---|
| `import math` | `data_loader.py` | Imported but never used |
| `from typing import Any` | `graph.py` | Imported but never used |
| `class AgentState(BaseModel)` | `models.py` | Defined but never imported; `GraphState` TypedDict in `graph.py` is the actual LangGraph state schema. `AgentState` was a duplicate Pydantic model that did not integrate with LangGraph's TypedDict machinery. |
| `EMBEDDING_MODEL = "text-embedding-3-small"` | `config.py` | Defined but never read; Chroma uses its built-in `DefaultEmbeddingFunction` |

---

### 15.4 Correctness & Robustness Improvements

#### R1 — Fixed HbA1c formula comment in `models.py`
The docstring on `hba1c_percent` said `(mmol/mol + 2.15) / 10.929` (wrong — divides the wrong quantity). The code itself was correct: `(mmol/mol / 10.929) + 2.15`. Corrected the comment to `IFCC → NGSP conversion: NGSP(%) = IFCC(mmol/mol) / 10.929 + 2.15`.

#### R2 — Guard added to `node_clinical_agent()` when no data is present
**Before:** If the Data Agent failed to load a patient (bad patient ID, file error), both `cgm_metrics` and `clinical_summary` would be `None`. The clinical agent would receive an empty prompt and generate a generic hallucinated interpretation with no factual grounding.

**After:** Added an early-return guard: if both are `None`, the node appends an explicit error message to state and adds the error to `state["errors"]`. The Report Agent will then report "Clinical interpretation skipped" rather than a hallucinated analysis.

#### R3 — `_float()` / `_str()` helpers moved out of loop
**Before:** Two helper functions were defined inside the `for _, row in df.iterrows()` loop in `load_patient_cgm()`. Python creates new function objects on each iteration — for a patient with 1,500 rows, this means 3,000 function allocations per parse.

**After:** Replaced with module-level `_safe_float()` and `_safe_str()` functions with a shared `_MISSING_STRINGS` frozenset. Also unified the sentinel string list between `_safe_str()` in the CGM parser and `_get()` in `load_clinical_summary()`.

#### R4 — Anthropic client instantiated once, not per-node-call
**Before:** Every graph node began with `client = anthropic.Anthropic()`, creating a new HTTP client and connection pool on every invocation.

**After:** A module-level lazy singleton `_anthropic_client` is created on first use via `_get_client()` and reused across all subsequent calls within the process.

#### R5 — Orchestrator JSON parsing hardened
**Before:** The orchestrator's JSON parsing would silently default to `route="single_patient", patient_id=None` on any parse failure — including when the model returned JSON wrapped in markdown code fences (` ```json ... ``` `), which Claude occasionally does.

**After:** Added a code-fence strip step before `json.loads()`.

#### R6 — `find_patient_file()` prefix match made unambiguous
**Before:** `pid.startswith(patient_id)` would match `"10011_..."` when the user typed `"1001"`, since `"10011"` starts with `"1001"`.

**After:** Changed to `pid.startswith(patient_id + "_") or pid == patient_id`, requiring an underscore separator after the numeric prefix to distinguish patients.

#### R7 — `_run_agent_loop` simplified signature
Removed the `client` parameter — the function now calls `_get_client()` internally. All four node functions that called `_run_agent_loop(client=client, ...)` were updated accordingly.

---

### 15.5 Features Planned But Not Yet Implemented

These are items that appear in the documentation but are missing from the current code:

| Feature | Documented In | Status |
|---|---|---|
| LangSmith tracing | §5 Skills Coverage Map | Not implemented — requires `LANGCHAIN_TRACING_V2=true` in `.env` and wrapping the graph. The LangGraph checkpoint infrastructure is in place. |
| Prompt caching (Anthropic) | §12.10, §14.11 | Not implemented — `cache_control: {"type": "ephemeral"}` needs to be added to system prompt blocks in `_run_agent_loop` and the two direct `client.messages.create` calls. |
| Human-in-the-loop checkpoint | §12.1 | Not implemented — requires `NodeInterrupt` in `node_report_agent` and stream-mode CLI handling. |
| Async/parallel Data + Population agents | §12.2 | Sequential in current implementation. |
| `tool_run_analysis_code` (CodeAct) | §14.2 | Not implemented — the CodeAct tool described in the HEARTS analysis section does not yet exist in `tools/`. |
| Data quality / coverage reporting | §14.9 | `tool_assess_data_quality` does not yet exist. |
| Eval harness refactor to `DiabetesEval` base class | §14.10 | `run_evals.py` is still a flat script. |
| Multi-provider support via LiteLLM | Previous conversation | Not in codebase — was discussed as an extension. |
