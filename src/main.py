import os
import sys
from pathlib import Path
from typing import Any

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import CHROMA_DB_DIR, DOCS_DIR
from src.vectorstore import ingest_documents
from src.agent import get_agent_executor

try:
    from rich.console import Console
    from rich.panel import Panel
    from rich.markdown import Markdown
    HAS_RICH = True
    console = Console()
except ImportError:
    HAS_RICH = False
    console = None

BANNER = """
========================================================================
   ____             _____ nsight
  |  _ \  _____   |_   _/ ____(_) __ _| |__ | |_
  | | | |/ _ \ \ / /| || (___ | |/ _` | '_ \| __|
  | |_| |  __/\ V / | | \___ \| | (_| | | | | |_
  |____/ \___| \_/  |_| ____) |_|\__, |_| |_|\__|
                                 |___/
      Autonomous Technical Research & RAG Agent
========================================================================
"""

def format_agent_output(output: Any) -> str:
    """Formats raw agent output into a clean string for console display."""
    if output is None:
        return ""
    if isinstance(output, str):
        return output
    if isinstance(output, list):
        parts = []
        for item in output:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                parts.append(item.get("text", str(item)))
            else:
                parts.append(str(item))
        return "\n".join(parts)
    if isinstance(output, dict):
        if "output" in output:
            return format_agent_output(output["output"])
        if "text" in output:
            return format_agent_output(output["text"])
        return str(output)
    return str(output)

def print_banner():
    if HAS_RICH and console:
        console.print(Panel.fit(
            "[bold cyan]DevInsight[/bold cyan]: Autonomous Technical Research & RAG Agent\n"
            "[dim]Type your engineering queries below. Type 'exit', 'quit', or 'q' to quit.[/dim]",
            title="[bold yellow]DevInsight CLI[/bold yellow]",
            border_style="cyan"
        ))
    else:
        print(BANNER)
        print("Type your engineering queries below. Type 'exit', 'quit', or 'q' to exit.\n")

def check_and_initialize_vectorstore():
    """Checks if ChromaDB directory exists and contains data; ingests documents if needed."""
    chroma_path = Path(CHROMA_DB_DIR)
    if not chroma_path.exists() or not any(chroma_path.iterdir()):
        if HAS_RICH and console:
            console.print("[yellow][*] Vector database not found or empty. Initializing document ingestion...[/yellow]")
        else:
            print("[*] Vector database not found or empty. Initializing document ingestion...")
        ingest_documents()

def main():
    print_banner()
    check_and_initialize_vectorstore()

    try:
        agent_executor = get_agent_executor(verbose=True)
    except Exception as e:
        if HAS_RICH and console:
            console.print(f"[bold red][!] Error initializing agent: {e}[/bold red]")
            console.print("[dim]Please check your .env file for valid API keys (OPENAI_API_KEY / GEMINI_API_KEY).[/dim]")
        else:
            print(f"[!] Error initializing agent: {e}")
            print("Please check your .env file for valid API keys (OPENAI_API_KEY / GEMINI_API_KEY).")
        return

    if HAS_RICH and console:
        console.print("[bold green][+] DevInsight Agent is online and ready.[/bold green]\n")
    else:
        print("[+] DevInsight Agent is online and ready.\n")

    while True:
        try:
            user_input = input("\n[DevInsight] > ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nExiting DevInsight. Goodbye!")
            break

        if not user_input:
            continue

        if user_input.lower() in ["exit", "quit", "q"]:
            print("Exiting DevInsight. Goodbye!")
            break

        if user_input.lower() in ["reingest", "ingest"]:
            print("[*] Re-ingesting documents...")
            ingest_documents()
            continue

        try:
            if HAS_RICH and console:
                console.print(f"\n[dim underline]Processing Query:[/dim underline] {user_input}\n")

            response = agent_executor.invoke({"input": user_input})
            output_text = format_agent_output(response.get("output", ""))

            if HAS_RICH and console:
                console.print("\n[bold green]DevInsight Response:[/bold green]")
                try:
                    console.print(Panel(Markdown(output_text), border_style="green", expand=False))
                except Exception:
                    console.print(Panel(output_text, border_style="green", expand=False))
            else:
                print("\n--- DevInsight Response ---")
                print(output_text)
                print("--------------------------")

        except Exception as e:
            if HAS_RICH and console:
                console.print(f"[bold red][!] Error executing query: {e}[/bold red]")
            else:
                print(f"[!] Error executing query: {e}")

if __name__ == "__main__":
    main()
