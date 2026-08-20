from typing import Any
try:
    from langchain.agents import AgentExecutor, create_tool_calling_agent
except ImportError:
    from langchain_classic.agents import AgentExecutor, create_tool_calling_agent
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

from src.config import get_llm
from src.tools import get_all_tools

SYSTEM_PROMPT = """You are DevInsight, an autonomous senior engineering assistant.
Your goal is to answer developer questions accurately.

Guidelines:
1. First, evaluate if the query relates to internal documents/codebase. If so, use the `internal_rag_tool`.
2. If live verification or mathematical computation is required, use the `python_executor_tool` to execute code and test results.
3. If information is absent from internal documents or requires external web data, use the `web_search_tool`.
4. Synthesize all retrieved outputs into a structured, technical response containing code blocks, explanations, and clear references."""

def get_agent_executor(verbose: bool = True) -> AgentExecutor:
    """
    Constructs and returns the DevInsight AgentExecutor configured with a tool-calling ReAct agent.
    """
    llm = get_llm()
    tools = get_all_tools()

    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        ("human", "{input}"),
        MessagesPlaceholder(variable_name="agent_scratchpad"),
    ])

    agent = create_tool_calling_agent(llm, tools, prompt)

    agent_executor = AgentExecutor(
        agent=agent,
        tools=tools,
        verbose=verbose,
        handle_parsing_errors=True
    )
    return agent_executor

def run_agent_query(query: str, verbose: bool = True) -> str:
    """
    Executes a developer query through the DevInsight agent executor and returns the final response string.
    """
    agent_executor = get_agent_executor(verbose=verbose)
    response = agent_executor.invoke({"input": query})
    return response.get("output", "")
