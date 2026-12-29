"""Interactive CLI playground for Agentic CRAG + Multi-Hop."""

from __future__ import annotations

import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from playground.engine import HybridIndex, load_documents, run_crag, run_naive_rag

load_dotenv(ROOT_DIR / ".env")
console = Console()


def main() -> None:
    chunks = load_documents(ROOT_DIR / "data" / "raw")
    index = HybridIndex(chunks)

    provider = "demo"
    if os.getenv("GOOGLE_API_KEY"):
        provider = "gemini"
    elif os.getenv("OPENAI_API_KEY"):
        provider = "openai"

    console.print(
        Panel(
            f"[bold cyan]Agentic CRAG + Multi-Hop CLI Playground[/bold cyan]\n"
            f"Indexed [bold]{len(chunks)}[/bold] chunks from [code]data/raw[/code] | Active mode: [bold green]{provider}[/bold green]\n"
            f"Type [bold]mode demo|gemini|openai[/bold] to switch, or [bold]exit[/bold] to quit.",
            expand=False,
        )
    )

    sample_questions = [
        "How did the HelixAI acquisition impact NovaCloud Q3 gross margin and total GPU capacity?",
        "Which RAG architecture had the lowest hallucination rate in VectraDB benchmark and how does it affect NovaSearch v3 Q4 LLM calls?",
        "What is the capital of France and who is its president?",
    ]
    console.print("[dim]Sample questions (enter 1, 2, 3 or type your own):[/dim]")
    for i, sq in enumerate(sample_questions, 1):
        console.print(f"  [cyan]{i}.[/cyan] {sq}")

    while True:
        raw = console.input("\n[bold yellow]Question>[/bold yellow] ").strip()
        if not raw:
            continue
        if raw.lower() in {"exit", "quit", "q"}:
            break
        if raw.lower().startswith("mode "):
            candidate = raw.split(maxsplit=1)[1].strip().lower()
            if candidate in {"demo", "gemini", "openai"}:
                provider = candidate
                console.print(f"[green]Switched mode to {provider}[/green]")
            else:
                console.print("[red]Choose: demo, gemini, or openai[/red]")
            continue

        question = sample_questions[int(raw) - 1] if raw in {"1", "2", "3"} else raw

        crag_res = run_crag(index, question, provider=provider)
        naive_res = run_naive_rag(index, question, provider=provider)

        table = Table(title="LangGraph Execution Trace", show_lines=True)
        table.add_column("Step", style="cyan", width=34)
        table.add_column("Detail", style="white")
        for step in crag_res["trace"]:
            table.add_row(step["step"], step["detail"])
        console.print(table)

        console.print(Panel(crag_res["answer"], title="Agentic CRAG Answer", border_style="green"))
        console.print(Panel(naive_res["answer"], title="Naive RAG Baseline", border_style="yellow"))


if __name__ == "__main__":
    main()
