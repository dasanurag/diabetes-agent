"""CLI entry point for the DiabetesInsight agent."""

from __future__ import annotations
import uuid
from typing import Optional

import typer
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn

from .graph import get_graph
from .tools.population_tools import tool_build_population_index

app = typer.Typer(help="DiabetesInsight — Multi-agent clinical CGM analysis")
console = Console()


@app.command()
def chat(
    patient: Optional[str] = typer.Option(None, "--patient", "-p", help="Start with a specific patient ID"),
    thread_id: Optional[str] = typer.Option(None, "--thread", "-t", help="Resume an existing session thread"),
):
    """Start an interactive chat session with the diabetes analysis agent."""
    graph = get_graph()
    session_id = thread_id or str(uuid.uuid4())[:8]
    config = {"configurable": {"thread_id": session_id}}

    console.print(Panel.fit(
        "[bold cyan]DiabetesInsight[/bold cyan] — Multi-Agent Clinical CGM Analysis\n"
        f"[dim]Session: {session_id}[/dim]\n"
        "[dim]Type 'quit' to exit, 'help' for example queries[/dim]",
        border_style="cyan",
    ))

    if patient:
        console.print(f"[dim]Starting with patient {patient}...[/dim]")

    while True:
        try:
            if patient:
                user_input = f"Analyze patient {patient}"
                patient = None  # only auto-load once
            else:
                user_input = console.input("\n[bold green]You:[/bold green] ").strip()

            if not user_input:
                continue
            if user_input.lower() in ("quit", "exit", "q"):
                break
            if user_input.lower() == "help":
                _show_help()
                continue

            with Progress(
                SpinnerColumn(),
                TextColumn("[progress.description]{task.description}"),
                console=console,
                transient=True,
            ) as progress:
                progress.add_task("Agents thinking...", total=None)
                result = graph.invoke(
                    {"messages": [{"role": "user", "content": user_input}], "errors": []},
                    config=config,
                )

            # Show the final report if available, else last agent message
            output = result.get("final_report") or _last_agent_message(result)
            if output:
                console.print("\n[bold blue]Agent:[/bold blue]")
                console.print(Markdown(output))

        except KeyboardInterrupt:
            break
        except Exception as e:
            console.print(f"[red]Error: {e}[/red]")

    console.print("\n[dim]Session ended.[/dim]")


@app.command()
def analyze(
    patient_id: str = typer.Argument(..., help="Patient ID to analyze"),
    output_file: Optional[str] = typer.Option(None, "--output", "-o", help="Save report to file"),
):
    """Analyze a single patient and print the clinical report."""
    graph = get_graph()
    config = {"configurable": {"thread_id": str(uuid.uuid4())}}

    with Progress(SpinnerColumn(), TextColumn("{task.description}"), transient=True) as p:
        p.add_task(f"Analyzing patient {patient_id}...", total=None)
        result = graph.invoke(
            {"messages": [{"role": "user", "content": f"Analyze patient {patient_id}"}], "errors": []},
            config=config,
        )

    report = result.get("final_report", "No report generated.")
    console.print(Markdown(report))

    if output_file:
        with open(output_file, "w") as f:
            f.write(report)
        console.print(f"\n[green]Report saved to {output_file}[/green]")


@app.command()
def build_index(
    force: bool = typer.Option(False, "--force", "-f", help="Force rebuild even if index exists"),
):
    """Build the population vector index (run once before using similarity search)."""
    console.print("[yellow]Building population index...[/yellow]")
    result = tool_build_population_index(force_rebuild=force)
    console.print(f"[green]Done.[/green] Indexed: {result['indexed']}, "
                  f"Already existed: {result['already_existed']}, "
                  f"Total in index: {result['total_in_index']}")
    if result["errors"]:
        console.print(f"[yellow]Errors: {result['errors']}[/yellow]")


@app.command()
def cohort():
    """Show cohort-level statistics."""
    from .tools.population_tools import tool_cohort_statistics
    stats = tool_cohort_statistics("all")
    for dtype, s in stats["cohort_statistics"].items():
        console.print(Panel(
            f"Patients: {s['n_patients']}\n"
            f"Age: {s['age_mean']} years (range {s['age_range'][0]}–{s['age_range'][1]})\n"
            f"Female: {s['gender_female_pct']}%\n"
            f"Hypoglycemia prevalence: {s['hypoglycemia_prevalence_pct']}%\n"
            f"Mean HbA1c: {s['hba1c_mmol_mean']} mmol/mol",
            title=f"[bold]{dtype}[/bold]",
            border_style="blue",
        ))


def _last_agent_message(result: dict) -> str:
    messages = result.get("messages", [])
    for msg in reversed(messages):
        if msg.get("role") == "assistant" and isinstance(msg.get("content"), str):
            return msg["content"]
    return ""


def _show_help():
    console.print(Markdown("""
## Example queries

**Single patient:**
- `Analyze patient 1001`
- `What is the TIR for patient 2034?`
- `How many hypoglycemia events did patient 1003 have?`
- `Compare GMI vs HbA1c for patient 2001`

**Population:**
- `Which patients have the worst time in range?`
- `Show me T1DM patients with neuropathy`
- `What's the average TIR across all T2DM patients?`
- `Which patients are most similar to patient 1001?`

**Comparison:**
- `How does T1DM vs T2DM compare in hypoglycemia rates?`
- `Which patient has the highest glycemic variability?`
"""))


if __name__ == "__main__":
    app()
