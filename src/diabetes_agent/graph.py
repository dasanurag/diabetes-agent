"""LangGraph multi-agent graph definition."""

from __future__ import annotations
import json
import os
from typing import Annotated, Optional

import anthropic
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import MemorySaver
from typing_extensions import TypedDict

from .config import ORCHESTRATOR_MODEL, CLINICAL_MODEL, DATA_MODEL
from .agents.prompts import (
    ORCHESTRATOR_SYSTEM, DATA_AGENT_SYSTEM,
    CLINICAL_AGENT_SYSTEM, POPULATION_AGENT_SYSTEM, REPORT_AGENT_SYSTEM,
)
from .tools.cgm_tools import (
    tool_load_and_compute_metrics,
    tool_get_cgm_timeseries,
    tool_get_insulin_events,
)
from .tools.patient_tools import (
    tool_list_patients,
    tool_get_clinical_summary,
    tool_search_patients_by_criteria,
)
from .tools.population_tools import (
    tool_build_population_index,
    tool_find_similar_patients,
    tool_cohort_statistics,
    tool_rank_patients_by_metric,
)


# ---------------------------------------------------------------------------
# Module-level Anthropic client — created once, reused across all node calls
# ---------------------------------------------------------------------------

_anthropic_client: Optional[anthropic.Anthropic] = None


def _get_client():
    global _anthropic_client
    if _anthropic_client is None:
        openrouter_key = os.environ.get("OPENROUTER_API_KEY")
        if openrouter_key:
            from .openrouter_compat import OpenRouterClient
            _anthropic_client = OpenRouterClient(api_key=openrouter_key)
        else:
            _anthropic_client = anthropic.Anthropic()
    return _anthropic_client


# ---------------------------------------------------------------------------
# Graph state
# ---------------------------------------------------------------------------

class GraphState(TypedDict):
    messages: Annotated[list, add_messages]
    patient_id: Optional[str]
    cgm_metrics: Optional[dict]
    clinical_summary: Optional[dict]
    population_match: Optional[dict]
    clinical_interpretation: Optional[str]
    final_report: Optional[str]
    route: Optional[str]
    errors: list[str]


# ---------------------------------------------------------------------------
# Tool registry — maps tool name → callable
# ---------------------------------------------------------------------------

TOOL_REGISTRY = {
    "load_and_compute_metrics": tool_load_and_compute_metrics,
    "get_cgm_timeseries": tool_get_cgm_timeseries,
    "get_insulin_events": tool_get_insulin_events,
    "list_patients": tool_list_patients,
    "get_clinical_summary": tool_get_clinical_summary,
    "search_patients_by_criteria": tool_search_patients_by_criteria,
    "build_population_index": tool_build_population_index,
    "find_similar_patients": tool_find_similar_patients,
    "cohort_statistics": tool_cohort_statistics,
    "rank_patients_by_metric": tool_rank_patients_by_metric,
}

TOOL_SCHEMAS = [
    {
        "name": "load_and_compute_metrics",
        "description": "Load CGM data for a patient and compute all clinical metrics (TIR, GMI, CV, MAGE, hypoglycemia events). Use this first for any single-patient analysis.",
        "input_schema": {
            "type": "object",
            "properties": {
                "patient_id": {"type": "string", "description": "Patient ID, e.g. '1001' or '2034'"}
            },
            "required": ["patient_id"],
        },
    },
    {
        "name": "get_cgm_timeseries",
        "description": "Return a sample of raw CGM readings over time for a patient. Use when the user asks about glucose patterns, trends, or specific time periods.",
        "input_schema": {
            "type": "object",
            "properties": {
                "patient_id": {"type": "string"},
                "max_points": {"type": "integer", "default": 100},
            },
            "required": ["patient_id"],
        },
    },
    {
        "name": "get_insulin_events",
        "description": "Summarize all insulin dosing events for a patient. Use when analyzing insulin therapy or relating dosing to glucose patterns.",
        "input_schema": {
            "type": "object",
            "properties": {"patient_id": {"type": "string"}},
            "required": ["patient_id"],
        },
    },
    {
        "name": "list_patients",
        "description": "List available patients in the dataset. Use when user asks what patients are available.",
        "input_schema": {
            "type": "object",
            "properties": {
                "diabetes_type": {"type": "string", "enum": ["T1DM", "T2DM", "all"], "default": "all"},
                "limit": {"type": "integer", "default": 30},
            },
        },
    },
    {
        "name": "get_clinical_summary",
        "description": "Get clinical labs, demographics, complications, and medications for a patient.",
        "input_schema": {
            "type": "object",
            "properties": {"patient_id": {"type": "string"}},
            "required": ["patient_id"],
        },
    },
    {
        "name": "search_patients_by_criteria",
        "description": "Filter patients by clinical criteria: age, diabetes type, hypoglycemia history, complications.",
        "input_schema": {
            "type": "object",
            "properties": {
                "diabetes_type": {"type": "string", "default": "all"},
                "min_age": {"type": "integer", "default": 0},
                "max_age": {"type": "integer", "default": 120},
                "had_hypoglycemia": {"type": "string", "enum": ["yes", "no", "any"], "default": "any"},
                "has_complication": {"type": "string", "default": ""},
            },
        },
    },
    {
        "name": "build_population_index",
        "description": "Build the vector index over all patient profiles. Must be run once before find_similar_patients.",
        "input_schema": {
            "type": "object",
            "properties": {
                "force_rebuild": {"type": "boolean", "default": False}
            },
        },
    },
    {
        "name": "find_similar_patients",
        "description": "Find the most clinically similar patients to a given patient using vector similarity over their full profile (demographics, labs, CGM metrics, complications).",
        "input_schema": {
            "type": "object",
            "properties": {
                "patient_id": {"type": "string"},
                "top_k": {"type": "integer", "default": 5},
            },
            "required": ["patient_id"],
        },
    },
    {
        "name": "cohort_statistics",
        "description": "Get population-level statistics (age, HbA1c, hypoglycemia prevalence) for T1DM, T2DM, or both.",
        "input_schema": {
            "type": "object",
            "properties": {
                "diabetes_type": {"type": "string", "default": "all"}
            },
        },
    },
    {
        "name": "rank_patients_by_metric",
        "description": "Rank all patients by a CGM metric (tir, cv, gmi, mage, tbr_l1, tbr_l2, tar_l1, tar_l2). Takes 30-60 seconds.",
        "input_schema": {
            "type": "object",
            "properties": {
                "metric": {"type": "string", "description": "One of: tir, tbr_l1, tbr_l2, tar_l1, tar_l2, cv, gmi, mage"},
                "diabetes_type": {"type": "string", "default": "all"},
                "ascending": {"type": "boolean", "default": True},
                "top_n": {"type": "integer", "default": 10},
            },
            "required": ["metric"],
        },
    },
]


# ---------------------------------------------------------------------------
# Agent node helper: run a tool-calling loop with one agent
# ---------------------------------------------------------------------------

def _run_agent_loop(
    model: str,
    system: str,
    messages: list[dict],
    tools: list[dict],
    max_iterations: int = 10,
) -> tuple[str, list[dict]]:
    """Run an Anthropic tool-calling loop until stop_reason='end_turn'."""
    client = _get_client()
    msgs = list(messages)

    for _ in range(max_iterations):
        response = client.messages.create(
            model=model,
            max_tokens=4096,
            system=system,
            tools=tools,
            messages=msgs,
        )

        text_blocks = [b.text for b in response.content if b.type == "text"]
        tool_use_blocks = [b for b in response.content if b.type == "tool_use"]

        # Store assistant message — SDK objects are serialized by the client on next call
        msgs.append({"role": "assistant", "content": response.content})

        if response.stop_reason == "end_turn" or not tool_use_blocks:
            return "\n".join(text_blocks), msgs

        tool_results = []
        for tb in tool_use_blocks:
            fn = TOOL_REGISTRY.get(tb.name)
            if fn is None:
                result = {"error": f"Unknown tool: {tb.name}"}
            else:
                try:
                    result = fn(**tb.input)
                except Exception as e:
                    result = {"error": str(e)}

            tool_results.append({
                "type": "tool_result",
                "tool_use_id": tb.id,
                "content": json.dumps(result, default=str),
            })

        msgs.append({"role": "user", "content": tool_results})

    return "Max iterations reached.", msgs


def _last_user_message(state: GraphState) -> str:
    """Return the content of the most recent user message in the thread."""
    for msg in reversed(state["messages"]):
        role = msg.get("role") if isinstance(msg, dict) else getattr(msg, "role", None)
        content = msg.get("content") if isinstance(msg, dict) else getattr(msg, "content", "")
        if role == "user" and isinstance(content, str):
            return content
    return ""


# ---------------------------------------------------------------------------
# Graph nodes
# ---------------------------------------------------------------------------

def node_orchestrator(state: GraphState) -> GraphState:
    """Route the query and extract patient ID."""
    client = _get_client()
    user_msg = _last_user_message(state)

    routing_prompt = (
        f'The user asked: "{user_msg}"\n\n'
        "Determine:\n"
        "1. Query type: 'single_patient', 'population', 'comparison', or 'other'\n"
        "2. Patient ID if mentioned (e.g. 1001, 2034) — null if absent.\n\n"
        'Respond with JSON only: {"route": "...", "patient_id": "..." or null}'
    )

    response = client.messages.create(
        model=ORCHESTRATOR_MODEL,
        max_tokens=256,
        messages=[{"role": "user", "content": routing_prompt}],
    )
    try:
        text = response.content[0].text.strip()
        # Strip markdown code fences if the model wraps the JSON
        if text.startswith("```"):
            text = text.split("```")[1]
            if text.startswith("json"):
                text = text[4:]
        routing = json.loads(text)
        route = routing.get("route", "single_patient")
        patient_id = routing.get("patient_id") or None
    except Exception:
        route = "single_patient"
        patient_id = None

    return {**state, "route": route, "patient_id": patient_id}


def node_data_agent(state: GraphState) -> GraphState:
    """Load patient data and compute CGM metrics."""
    user_query = _last_user_message(state)
    patient_id = state.get("patient_id", "")

    init_msg = (
        f"The user asked: {user_query}\n\n"
        f"Patient to analyze: {patient_id or 'not specified'}.\n\n"
        "Load the patient data, compute all CGM metrics, and summarize the results."
    )

    final_text, msgs = _run_agent_loop(
        model=DATA_MODEL,
        system=DATA_AGENT_SYSTEM,
        messages=[{"role": "user", "content": init_msg}],
        tools=[s for s in TOOL_SCHEMAS if s["name"] in (
            "load_and_compute_metrics", "get_cgm_timeseries",
            "get_insulin_events", "list_patients",
        )],
    )

    # Extract structured metrics from tool_result blocks in the message history
    cgm_metrics = state.get("cgm_metrics")
    clinical_summary = state.get("clinical_summary")

    for msg in msgs:
        content = msg.get("content") if isinstance(msg, dict) else []
        if not isinstance(content, list):
            continue
        for block in content:
            if not isinstance(block, dict) or block.get("type") != "tool_result":
                continue
            try:
                data = json.loads(block["content"])
                if "metrics" in data:
                    cgm_metrics = data["metrics"]
                if "clinical" in data and data["clinical"]:
                    clinical_summary = data["clinical"]
            except Exception:
                pass

    new_messages = state["messages"] + [
        {"role": "assistant", "content": f"[Data Agent]\n{final_text}"}
    ]
    return {**state, "messages": new_messages, "cgm_metrics": cgm_metrics, "clinical_summary": clinical_summary}


def node_population_agent(state: GraphState) -> GraphState:
    """Find similar patients and compute cohort context."""
    patient_id = state.get("patient_id")
    # Use the actual current user query, not state["messages"][0] which may be
    # a stale message from an earlier turn in a multi-turn session.
    user_query = _last_user_message(state)

    if patient_id:
        init_msg = (
            f"Find similar patients to {patient_id} and provide cohort context. "
            "Also compute how this patient's metrics compare to the broader cohort."
        )
    else:
        init_msg = user_query or "Summarize cohort statistics."

    final_text, _ = _run_agent_loop(
        model=DATA_MODEL,
        system=POPULATION_AGENT_SYSTEM,
        messages=[{"role": "user", "content": init_msg}],
        tools=[s for s in TOOL_SCHEMAS if s["name"] in (
            "build_population_index", "find_similar_patients",
            "cohort_statistics", "rank_patients_by_metric",
            "search_patients_by_criteria",
        )],
    )

    new_messages = state["messages"] + [
        {"role": "assistant", "content": f"[Population Agent]\n{final_text}"}
    ]
    return {**state, "messages": new_messages, "population_match": {"summary": final_text}}


def node_clinical_agent(state: GraphState) -> GraphState:
    """Interpret metrics in clinical context."""
    client = _get_client()

    # Guard: refuse to interpret if there is nothing to interpret
    if not state.get("cgm_metrics") and not state.get("clinical_summary"):
        error_msg = (
            "Clinical interpretation skipped: no CGM metrics or clinical summary "
            "available. The Data Agent may not have successfully loaded the patient."
        )
        new_messages = state["messages"] + [
            {"role": "assistant", "content": f"[Clinical Agent]\n{error_msg}"}
        ]
        errors = list(state.get("errors", [])) + [error_msg]
        return {**state, "messages": new_messages, "clinical_interpretation": error_msg, "errors": errors}

    context_parts = []
    if state.get("cgm_metrics"):
        context_parts.append(f"CGM Metrics:\n{json.dumps(state['cgm_metrics'], indent=2, default=str)}")
    if state.get("clinical_summary"):
        context_parts.append(f"Clinical Summary:\n{json.dumps(state['clinical_summary'], indent=2, default=str)}")
    if state.get("population_match"):
        context_parts.append(f"Population Context:\n{state['population_match'].get('summary', '')}")

    prompt = (
        "Please provide a clinical interpretation of the following patient data:\n\n"
        + "\n\n".join(context_parts)
        + "\n\nStructure your interpretation as:\n"
        "1. Overall glycemic control (well-controlled / suboptimal / poor)\n"
        "2. Key findings (3-5 bullet points)\n"
        "3. Clinical concerns with severity and recommendations\n"
        "4. Medication context\n"
        "5. Any HbA1c vs GMI discrepancy notes"
    )

    response = client.messages.create(
        model=CLINICAL_MODEL,
        max_tokens=2048,
        system=CLINICAL_AGENT_SYSTEM,
        messages=[{"role": "user", "content": prompt}],
    )
    interpretation = response.content[0].text

    new_messages = state["messages"] + [
        {"role": "assistant", "content": f"[Clinical Agent]\n{interpretation}"}
    ]
    return {**state, "messages": new_messages, "clinical_interpretation": interpretation}


def node_report_agent(state: GraphState) -> GraphState:
    """Generate the final clinical report."""
    client = _get_client()

    prompt = (
        "Generate a complete clinical report based on the following analysis:\n\n"
        f"Patient ID: {state.get('patient_id', 'Unknown')}\n\n"
        f"CGM Metrics: {json.dumps(state.get('cgm_metrics', {}), indent=2, default=str)}\n\n"
        f"Clinical Summary: {json.dumps(state.get('clinical_summary', {}), indent=2, default=str)}\n\n"
        f"Clinical Interpretation:\n{state.get('clinical_interpretation', 'Not available')}\n\n"
        f"Population Context:\n{state.get('population_match', {}).get('summary', 'Not computed')}"
    )

    response = client.messages.create(
        model=CLINICAL_MODEL,
        max_tokens=3000,
        system=REPORT_AGENT_SYSTEM,
        messages=[{"role": "user", "content": prompt}],
    )
    report = response.content[0].text

    new_messages = state["messages"] + [
        {"role": "assistant", "content": f"[Report Agent]\n{report}"}
    ]
    return {**state, "messages": new_messages, "final_report": report}


def node_population_query(state: GraphState) -> GraphState:
    """Handle pure population-level queries (no specific patient)."""
    return node_population_agent(state)


# ---------------------------------------------------------------------------
# Routing logic
# ---------------------------------------------------------------------------

def route_after_orchestrator(state: GraphState) -> str:
    route = state.get("route", "single_patient")
    if route == "population":
        return "population_query"
    return "data_agent"


# ---------------------------------------------------------------------------
# Build the graph
# ---------------------------------------------------------------------------

def build_graph():
    builder = StateGraph(GraphState)

    builder.add_node("orchestrator", node_orchestrator)
    builder.add_node("data_agent", node_data_agent)
    builder.add_node("population_agent", node_population_agent)
    builder.add_node("population_query", node_population_query)
    builder.add_node("clinical_agent", node_clinical_agent)
    builder.add_node("report_agent", node_report_agent)

    builder.set_entry_point("orchestrator")

    builder.add_conditional_edges("orchestrator", route_after_orchestrator, {
        "data_agent": "data_agent",
        "population_query": "population_query",
    })

    builder.add_edge("data_agent", "population_agent")
    builder.add_edge("population_agent", "clinical_agent")
    builder.add_edge("clinical_agent", "report_agent")
    builder.add_edge("report_agent", END)
    builder.add_edge("population_query", END)

    memory = MemorySaver()
    return builder.compile(checkpointer=memory)


_graph = None


def get_graph():
    global _graph
    if _graph is None:
        _graph = build_graph()
    return _graph
