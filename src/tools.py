import traceback
from typing import Any
from langchain_core.tools import tool
from langchain_experimental.utilities import PythonREPL

from src.vectorstore import get_retriever

def _normalize_input(val: Any) -> str:
    """Safely converts tool inputs (strings, lists, dicts) to a cleaned string."""
    if val is None:
        return ""
    if isinstance(val, str):
        return val.strip()
    if isinstance(val, list):
        flattened = []
        for item in val:
            norm = _normalize_input(item)
            if norm:
                flattened.append(norm)
        return "\n".join(flattened).strip()
    if isinstance(val, dict):
        for key in ["query", "code", "input", "text", "description"]:
            if key in val and val[key]:
                return _normalize_input(val[key])
        parts = []
        for k, v in val.items():
            norm_v = _normalize_input(v)
            if norm_v:
                parts.append(f"{k}: {norm_v}")
        return " ".join(parts).strip()
    return str(val).strip()

@tool
def internal_rag_tool(query: Any) -> str:
    """Useful for answering questions based on internal repository code, technical specifications, or uploaded company/project documentation."""
    try:
        clean_query = _normalize_input(query)
        if not clean_query:
            return "Error: Empty query provided to RAG tool."

        retriever = get_retriever()
        docs = retriever.invoke(clean_query)

        if not docs:
            return "No relevant internal documentation found for the query."

        results = []
        for i, doc in enumerate(docs, 1):
            source = doc.metadata.get("source", "Unknown Source")
            content = doc.page_content.strip()
            results.append(f"[Snippet {i} | Source: {source}]\n{content}")

        return "\n\n".join(results)
    except Exception as e:
        return f"Error executing internal RAG search: {str(e)}"

@tool
def python_executor_tool(code: Any) -> str:
    """Safely executes standard Python code snippets and returns stdout output or error messages. Use this to verify code functionality or perform calculations."""
    try:
        repl = PythonREPL()
        cleaned_code = _normalize_input(code)

        if cleaned_code.startswith("```python"):
            cleaned_code = cleaned_code[9:]
        elif cleaned_code.startswith("```"):
            cleaned_code = cleaned_code[3:]
        if cleaned_code.endswith("```"):
            cleaned_code = cleaned_code[:-3]
        cleaned_code = cleaned_code.strip()

        if not cleaned_code:
            return "Error: Empty code provided to Python executor tool."

        result = repl.run(cleaned_code)
        if not result or result.strip() == "":
            return "Code executed successfully with no stdout output."
        return result.strip()
    except Exception as e:
        return f"Error executing Python code: {str(e)}\n{traceback.format_exc()}"

@tool
def web_search_tool(query: Any) -> str:
    """Fetches up-to-date online documentation, syntax guidelines, or error handling solutions when information is missing locally."""
    try:
        clean_query = _normalize_input(query)
        if not clean_query:
            return "Error: Empty query provided to web search tool."

        # Attempt direct duckduckgo_search DDGS execution
        try:
            from duckduckgo_search import DDGS
            with DDGS() as ddgs:
                results = list(ddgs.text(clean_query, max_results=3))
                if results:
                    snippets = [f"[{r.get('title', '')}] {r.get('body', '')}" for r in results]
                    return "\n\n".join(snippets)
        except Exception:
            pass

        # Fallback to LangChain DuckDuckGoSearchRun
        from langchain_community.tools import DuckDuckGoSearchRun
        search = DuckDuckGoSearchRun()
        results = search.run(clean_query)
        if not results:
            return "No web search results found."
        return str(results)
    except Exception as e:
        return f"Error performing web search: {str(e)}"

def get_all_tools():
    """Returns the list of tools available to the DevInsight agent."""
    return [internal_rag_tool, python_executor_tool, web_search_tool]
