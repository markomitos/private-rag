import os
from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langchain_ollama import ChatOllama, OllamaEmbeddings

CHROMA_DIR = Path("./pharma_chroma_db")
EMBEDDING_MODEL = "bge-m3"
LLM_MODEL = "qwen3:8b"
TOP_K = 4


# ---------------------------------------------------------
# 1. Define Local Tools for the Agent
# ---------------------------------------------------------
@tool
def search_regulatory_docs(query: str) -> str:
    """Search the local confidential EMA/FDA PDF index (ChromaDB) for facts and citations."""
    if not CHROMA_DIR.exists() or not any(CHROMA_DIR.iterdir()):
        return "ERROR: Local ChromaDB index not found. Run rag_demo.py --rebuild first."

    embeddings = OllamaEmbeddings(model=EMBEDDING_MODEL)
    vectorstore = Chroma(persist_directory=str(CHROMA_DIR), embedding_function=embeddings)
    docs = vectorstore.as_retriever(search_kwargs={"k": TOP_K}).invoke(query)

    if not docs:
        return "No relevant documents found."

    formatted = []
    for d in docs:
        fname = os.path.basename(d.metadata.get("source", "unknown.pdf"))
        page_num = d.metadata.get("page", 0)
        display_page = page_num + 1 if isinstance(page_num, int) else page_num
        formatted.append(f"[{fname}, p. {display_page}]\n{d.page_content}")
    return "\n\n---\n\n".join(formatted)


@tool
def calculate_fda_penalty(days_uncorrected: int, daily_rate: float = 10000.0) -> str:
    """
    Calculate the maximum statutory FDA civil money penalty in USD.
    Uses a base proceeding penalty (default $10,000) plus daily_rate for each day
    the violation remains uncorrected past the 30-day window.
    """
    base_penalty = 10000.0
    if days_uncorrected < 0:
        days_uncorrected = 0
    total = base_penalty + (days_uncorrected * daily_rate)
    return (
        f"Base penalty: ${base_penalty:,.2f}\n"
        f"Days past 30-day window: {days_uncorrected}\n"
        f"Daily rate: ${daily_rate:,.2f}\n"
        f"Total statutory maximum: ${total:,.2f}"
    )


@tool
def draft_compliance_email(recipient: str, subject: str, key_points: str) -> str:
    """Format a ready-to-review internal compliance escalation email draft (does NOT send)."""
    return (
        f"--- DRAFT EMAIL (HUMAN REVIEW REQUIRED) ---\n"
        f"To: {recipient}\n"
        f"Subject: {subject}\n\n"
        f"Hello,\n\n"
        f"Please review the following regulatory compliance update:\n\n"
        f"{key_points}\n\n"
        f"Best regards,\n"
        f"Local Pharma Compliance Assistant\n"
        f"--- END DRAFT ---"
    )


TOOLS = [search_regulatory_docs, calculate_fda_penalty, draft_compliance_email]
TOOL_MAP = {t.name: t for t in TOOLS}


# ---------------------------------------------------------
# 2. Agent Execution Loop (Max 5 Tool Steps)
# ---------------------------------------------------------
def run_agent(user_query: str, model_name: str = LLM_MODEL, max_steps: int = 5) -> str:
    llm = ChatOllama(model=model_name, temperature=0).bind_tools(TOOLS)

    messages = [
        SystemMessage(
            content=(
                "You are a strict local pharmaceutical compliance agent. "
                "Use the provided tools when you need facts from documents, exact math, "
                "or a formatted email draft. Always cite document sources as [filename.pdf, p. X]. "
                "Never invent regulatory facts."
            )
        ),
        HumanMessage(content=user_query),
    ]

    for step in range(1, max_steps + 1):
        response = llm.invoke(messages)
        messages.append(response)

        if not response.tool_calls:
            return response.content

        for tc in response.tool_calls:
            name = tc["name"]
            args = tc["args"]
            print(f"[Step {step}] Tool call -> {name}({args})")

            tool_fn = TOOL_MAP.get(name)
            result = tool_fn.invoke(args) if tool_fn else f"Unknown tool: {name}"
            messages.append(ToolMessage(content=str(result), tool_call_id=tc["id"]))

    return "Reached maximum agent steps without a final answer."


if __name__ == "__main__":
    prompt = (
        "Check our FDA ClinicalTrials.gov guidance for the statutory maximum daily civil money "
        "penalty after the 30-day period. Then calculate the total maximum penalty if a violation "
        "goes uncorrected for 15 extra days. Finally, draft an internal escalation email to "
        "qa-director@company.com summarizing the exposure with the citation."
    )
    print(f"User Query:\n{prompt}\n")
    final_answer = run_agent(prompt)
    print("\n=== FINAL AGENT RESPONSE ===")
    print(final_answer)