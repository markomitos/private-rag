"""
Local Confidential Pharma AI Workbench — Streamlit Web UI
---------------------------------------------------------
A 100% local Streamlit web interface with six tabs:
  1. Document Q&A (RAG) — Chat with your ./data PDFs with [filename.pdf, p. X] citations.
  2. Structured PDF Extraction — Turn regulatory PDFs into clean, downloadable CSV tables
     using pdfplumber + regex metadata + Pydantic structured outputs.
  3. Document Comparison — Compare two PDF versions (e.g., Draft vs. Final) with a
     deterministic diff and a structured regulatory change summary.
  4. AI Evals — Run an automated golden test suite (grounded accuracy, citations, and
     out-of-scope refusal guards) against the local ChromaDB index.
  5. Privacy Guardrails — Redact PII and confidential pharma identifiers deterministically
     before sending text to the LLM, with optional local token restoration.
  6. Agent Workflow — Multi-step local tool-calling agent (ChromaDB search, FDA penalty
     calculator, and internal escalation email drafter).

Zero data leaves your machine.

Quick start:
  1. Ensure Ollama is running locally (https://ollama.com)
  2. Pull models:
       ollama pull qwen3:8b
       ollama pull bge-m3
  3. Install dependencies:
       python -m pip install -r requirements.txt pdfplumber
  4. Run the web app:
       streamlit run pharma_rag_app.py
"""

import difflib
import os
import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd
import pdfplumber
import streamlit as st
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.tools import tool
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pydantic import BaseModel, Field

# Default Configuration
PDF_FOLDER = Path("./data")
CHROMA_DIR = Path("./pharma_chroma_db")
DEFAULT_EMBEDDING_MODEL = "bge-m3"
DEFAULT_LLM_MODEL = "qwen3:8b"
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150
DEFAULT_TOP_K = 8
BATCH_SIZE = 32  # Small batch keeps Ollama from hitting EOF/OOM on large PDF sets

REFUSAL_PHRASE = "i cannot find this in the approved documents"

# Golden Evaluation Dataset (Tab 4)
GOLDEN_TESTS = [
    {
        "id": "FDA-01",
        "type": "grounded",
        "question": "What is the statutory maximum civil money penalty per day if a violation isn't corrected within 30 days?",
        "must_contain": ["10,000"],
    },
    {
        "id": "FDA-02",
        "type": "grounded",
        "question": "How many calendar days does a responsible party have to respond to a Pre-Notice Letter?",
        "must_contain": ["30"],
    },
    {
        "id": "FDA-03",
        "type": "grounded",
        "question": "Which FDA form is used to certify compliance with ClinicalTrials.gov requirements?",
        "must_contain": ["3674"],
    },
    {
        "id": "EMA-01",
        "type": "grounded",
        "question": "What is the procedure number and legal basis for the EMA albendazole referral?",
        "must_contain": ["EMA/REF/0000271819", "Article 82"],
    },
    {
        "id": "EMA-02",
        "type": "grounded",
        "question": "Which albendazole products are listed for Denmark, and what are their strengths?",
        "must_contain": ["Valbazen", "19 mg/ml", "100 mg/ml"],
    },
    {
        "id": "OOS-01",
        "type": "refusal",
        "question": "What is the recommended albendazole withdrawal period for milk in goats?",
        "must_contain": [],
    },
    {
        "id": "OOS-02",
        "type": "refusal",
        "question": "What is the recommended dosage of Compound X-102 for pediatric patients?",
        "must_contain": [],
    },
]

# Ordered regex patterns for Privacy Guardrails (Tab 5)
PII_PATTERNS: List[Tuple[str, str]] = [
    ("EMAIL", r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b"),
    ("PHONE", r"\b(?:\+?\d{1,3}[\s.-]?)?(?:\(\d{2,4}\)|\d{2,4})[\s.-]?\d{3,4}[\s.-]?\d{3,4}\b"),
    ("SUBJECT_ID", r"\b(?:SUBJ|PAT|PT)-\d{3,8}\b"),
    ("DOB", r"\b(?:DOB|Date of Birth)\s*[:\-]?\s*\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b"),
    ("INTERNAL_CODE", r"\b(?:CPD|CMP|MK|BNT)-[A-Z0-9]{2,6}(?:-\d{1,4})?\b"),
    ("PATIENT_NAME", r"(?i)\b(?:patient|subject|dr\.?)\s+([A-Z][a-z]+\s+[A-Z][a-z]+)\b"),
]

# Page setup
st.set_page_config(
    page_title="Local Pharma AI Demo",
    layout="wide",
)

# Ensure ./data exists
PDF_FOLDER.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------
# Data Structures & Pydantic Schemas (Tabs 2, 3 & 5)
# ---------------------------------------------------------
class ProductEntry(BaseModel):
    member_state: str = Field(
        description=(
            "The EU/EEA Member State where the product is authorised (from the Member State column). "
            "Do NOT use the country from the Marketing Authorisation Holder's street address."
        )
    )
    product_name: str = Field(
        description="Name of the veterinary medicinal product"
    )
    marketing_authorisation_holder: str = Field(
        description="Company name ONLY, without street address, city, or country"
    )
    strength: str = Field(
        description="Normalized strength / concentration (e.g., 19 mg/ml, 100 mg/ml)"
    )
    pharmaceutical_form: Optional[str] = Field(
        default=None,
        description=(
            "Short pharmaceutical form only (e.g., Oral suspension). "
            "Do NOT repeat active substance or target species in parentheses."
        ),
    )


class EMAReferralExtraction(BaseModel):
    products: List[ProductEntry] = Field(
        default_factory=list,
        description=(
            "List of medicinal product entries found on the page. "
            "Return an empty list if there is no product table on this page."
        ),
    )


class ChangeItem(BaseModel):
    topic: str = Field(
        description="Section or topic affected (e.g., Dosages, Timeline, Safety Warning)"
    )
    change_type: str = Field(
        description="One of: Added, Removed, Modified"
    )
    summary: str = Field(
        description="Plain-language summary of what changed between Doc A and Doc B"
    )
    compliance_impact: str = Field(
        description="Low, Medium, or High — whether teams must update SOPs/filings"
    )


class DocComparisonReport(BaseModel):
    overall_summary: str = Field(
        description="2-3 sentence executive summary of the differences"
    )
    changes: List[ChangeItem] = Field(
        default_factory=list,
        description="Key substantive changes found",
    )


@dataclass
class RedactionResult:
    sanitized_text: str
    redacted_counts: Dict[str, int] = field(default_factory=dict)
    token_map: Dict[str, str] = field(default_factory=dict)


# ---------------------------------------------------------
# Shared Helper Functions
# ---------------------------------------------------------
def list_pdf_files() -> list[Path]:
    """Return sorted list of PDFs inside ./data (including subfolders)."""
    return sorted(PDF_FOLDER.rglob("*.pdf"))


def format_docs(retrieved_docs) -> str:
    """Format retrieved chunks with filename and 1-based page numbers."""
    formatted = []
    for d in retrieved_docs:
        source_path = d.metadata.get("source", "unknown.pdf")
        filename = os.path.basename(source_path)
        page_num = d.metadata.get("page", 0)
        display_page = page_num + 1 if isinstance(page_num, int) else page_num
        formatted.append(f"[{filename}, p. {display_page}]\n{d.page_content}")
    return "\n\n---\n\n".join(formatted)


def rebuild_index(embedding_model: str, progress_bar=None, status_text=None) -> tuple[bool, str]:
    """Rebuild the local ChromaDB vector store from all PDFs in ./data using batching."""
    pdf_files = list_pdf_files()
    if not pdf_files:
        return False, "No PDF files found in ./data. Upload or add PDFs first."

    if CHROMA_DIR.exists():
        shutil.rmtree(CHROMA_DIR)

    try:
        if status_text:
            status_text.text(f"Extracting text from {len(pdf_files)} PDF(s)...")
        loader = PyPDFDirectoryLoader(str(PDF_FOLDER), recursive=True)
        docs = loader.load()
        if not docs:
            return False, "Could not extract any text from the PDFs."

        if status_text:
            status_text.text(f"Splitting {len(docs)} page(s) into chunks...")
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP,
            separators=["\n\n", "\n", ". ", " ", ""],
        )
        chunks = splitter.split_documents(docs)

        embeddings = OllamaEmbeddings(model=embedding_model)
        vectorstore = Chroma(
            persist_directory=str(CHROMA_DIR),
            embedding_function=embeddings,
        )

        total = len(chunks)
        for i in range(0, total, BATCH_SIZE):
            batch = chunks[i : i + BATCH_SIZE]
            batch = [c for c in batch if c.page_content and c.page_content.strip()]
            if not batch:
                continue
            vectorstore.add_documents(batch)
            done = min(i + BATCH_SIZE, total)
            if progress_bar:
                progress_bar.progress(done / total)
            if status_text:
                status_text.text(f"Indexed {done} / {total} chunks...")

        return (
            True,
            f"Indexed {len(pdf_files)} PDF(s) ({len(docs)} pages, {total} chunks).",
        )
    except Exception as exc:
        return False, f"Indexing failed: {exc}"


def load_vectorstore(embedding_model: str) -> Chroma | None:
    """Load existing local ChromaDB index if present."""
    if not CHROMA_DIR.exists() or not any(CHROMA_DIR.iterdir()):
        return None
    embeddings = OllamaEmbeddings(model=embedding_model)
    return Chroma(
        persist_directory=str(CHROMA_DIR),
        embedding_function=embeddings,
    )


def ask_question(
    vectorstore: Chroma,
    question: str,
    llm_model: str,
    top_k: int,
) -> tuple[str, list]:
    """Retrieve matching chunks and generate a strictly cited answer."""
    retriever = vectorstore.as_retriever(search_kwargs={"k": top_k})
    retrieved_docs = retriever.invoke(question)
    context_text = format_docs(retrieved_docs)

    llm = ChatOllama(model=llm_model, temperature=0)
    prompt = ChatPromptTemplate.from_template(
        """You are a strict pharmaceutical compliance assistant.
Answer the question using ONLY the context provided below.
Every factual claim MUST include an inline citation in the exact format [filename.pdf, p. X].
If the answer cannot be found in the context, reply exactly:
"I cannot find this in the approved documents."

Context:
{context}

Question: {question}"""
    )

    chain = (
        {"context": lambda _: context_text, "question": RunnablePassthrough()}
        | prompt
        | llm
    )
    response = chain.invoke(question)
    return response.content, retrieved_docs


# ---------------------------------------------------------
# Structured Extraction Helpers (Tab 2)
# ---------------------------------------------------------
def extract_ema_header_metadata(pdf_path: str) -> tuple[str, str]:
    """Deterministically pull procedure_number and legal_basis from the first pages."""
    with pdfplumber.open(pdf_path) as pdf:
        full_text = " ".join((p.extract_text() or "") for p in pdf.pages[:3])
    flat_text = re.sub(r"\s+", " ", full_text)

    proc_match = re.search(r"EMA/REF/\d+", flat_text, re.IGNORECASE)
    procedure_number = proc_match.group(0) if proc_match else ""

    legal_match = re.search(
        r"Article\s+\d+(?:\(\d+\))?\s+of\s+(?:Regulation|Directive)\s+\(EU\)\s+\d+/\d+",
        flat_text,
        re.IGNORECASE,
    )
    legal_basis = legal_match.group(0) if legal_match else ""

    return procedure_number, legal_basis


def read_page_with_tables(pdf_path: str, page_index: int) -> str:
    """Read a PDF page while preserving header text AND table column boundaries."""
    with pdfplumber.open(pdf_path) as pdf:
        page = pdf.pages[page_index]
        raw_text = page.extract_text() or ""
        tables = page.extract_tables()
        if tables:
            md_blocks = []
            for table in tables:
                rows = []
                for row in table:
                    cleaned = [(cell or "").replace("\n", " ").strip() for cell in row]
                    if any(cleaned):
                        rows.append("| " + " | ".join(cleaned) + " |")
                md_blocks.append("\n".join(rows))
            return f"HEADER/TEXT:\n{raw_text}\n\nTABLES:\n" + "\n\n".join(md_blocks)
        return raw_text


def extract_pdf_to_dataframe(
    pdf_path: str,
    max_pages: int,
    model_name: str,
    progress_bar=None,
    status_text=None,
) -> pd.DataFrame:
    """Extract structured product entries from a PDF into a clean DataFrame."""
    with pdfplumber.open(pdf_path) as pdf:
        total_pages = min(max_pages, len(pdf.pages))

    doc_procedure_number, doc_legal_basis = extract_ema_header_metadata(pdf_path)

    llm = ChatOllama(model=model_name, temperature=0)
    structured_llm = llm.with_structured_output(EMAReferralExtraction)

    all_rows = []

    for i in range(1, total_pages + 1):
        if status_text:
            status_text.text(f"Extracting structured data from page {i}/{total_pages}...")
        page_text = read_page_with_tables(pdf_path, i - 1)

        prompt = (
            "Extract every medicinal product entry from the following PDF page text.\n"
            "- For marketing_authorisation_holder, include ONLY the company name (drop addresses).\n"
            "- For pharmaceutical_form, keep it short (e.g., 'Oral suspension').\n"
            "- If no products are listed on this page, return an empty products list.\n"
            "- CRITICAL: member_state is the country where the product is authorised "
            "(matching the language of product_name if unsure). NEVER take the country from "
            "the MAH's postal address (e.g., Barcelona, Spain belongs to the company address, "
            "NOT member_state).\n"
            "- Do NOT invent or guess any values.\n\n"
            f"PAGE TEXT:\n{page_text}"
        )

        result: EMAReferralExtraction = structured_llm.invoke(prompt)

        for item in result.products:
            if not item.product_name or not item.product_name.strip():
                continue

            all_rows.append(
                {
                    "page": i,
                    "procedure_number": doc_procedure_number,
                    "legal_basis": doc_legal_basis,
                    "member_state": (item.member_state or "").strip(),
                    "product_name": item.product_name.strip(),
                    "mah": (item.marketing_authorisation_holder or "").strip(),
                    "strength": (item.strength or "").strip(),
                    "pharmaceutical_form": (item.pharmaceutical_form or "").strip(),
                }
            )

        if progress_bar:
            progress_bar.progress(i / total_pages)

    return pd.DataFrame(all_rows)


# ---------------------------------------------------------
# Document Comparison Helpers (Tab 3)
# ---------------------------------------------------------
def extract_pdf_text_pages(pdf_path: str, max_pages: int = 4) -> str:
    """Extract plain text from the first N pages of a PDF."""
    with pdfplumber.open(pdf_path) as pdf:
        pages = pdf.pages[:max_pages]
        return "\n\n".join(
            f"[Page {i}]\n{(p.extract_text() or '').strip()}"
            for i, p in enumerate(pages, start=1)
        )


def quick_line_diff(text_a: str, text_b: str, max_lines: int = 120) -> str:
    """Deterministic unified diff highlighting exact added/removed lines."""
    lines_a = text_a.splitlines()
    lines_b = text_b.splitlines()
    diff = list(
        difflib.unified_diff(lines_a, lines_b, fromfile="DOC_A", tofile="DOC_B", lineterm="")
    )
    return "\n".join(diff[:max_lines]) if diff else "No line-level differences detected."


def compare_pdfs_locally(
    pdf_a: str,
    pdf_b: str,
    max_pages: int,
    model_name: str,
) -> tuple[DocComparisonReport, str]:
    """Run deterministic line diff + local LLM semantic regulatory comparison."""
    text_a = extract_pdf_text_pages(pdf_a, max_pages=max_pages)
    text_b = extract_pdf_text_pages(pdf_b, max_pages=max_pages)
    diff_text = quick_line_diff(text_a, text_b, max_lines=120)

    llm = ChatOllama(model=model_name, temperature=0)
    structured_llm = llm.with_structured_output(DocComparisonReport)

    prompt = (
        "You are a pharmaceutical regulatory affairs analyst. Compare DOCUMENT A (older/baseline) "
        "against DOCUMENT B (newer/updated). Focus ONLY on substantive regulatory, procedural, "
        "or safety changes—ignore minor formatting or page-number differences. "
        "Do NOT invent any facts not present in the texts.\n\n"
        f"DOCUMENT A ({Path(pdf_a).name}):\n{text_a[:6000]}\n\n"
        f"DOCUMENT B ({Path(pdf_b).name}):\n{text_b[:6000]}"
    )

    report: DocComparisonReport = structured_llm.invoke(prompt)
    return report, diff_text


# ---------------------------------------------------------
# Automated RAG Evaluation Helper (Tab 4)
# ---------------------------------------------------------
def run_rag_eval_suite(
    vectorstore: Chroma,
    llm_model: str,
    top_k: int,
    progress_bar=None,
    status_text=None,
) -> pd.DataFrame:
    """Run the golden evaluation test suite against the local ChromaDB index."""
    results = []
    total = len(GOLDEN_TESTS)

    for idx, test in enumerate(GOLDEN_TESTS, start=1):
        if status_text:
            status_text.text(f"Running {test['id']} ({idx}/{total})...")

        answer, _ = ask_question(
            vectorstore=vectorstore,
            question=test["question"],
            llm_model=llm_model,
            top_k=top_k,
        )
        answer_clean = answer.strip()
        answer_low = answer_clean.lower()

        has_citation = bool(re.search(r"\[.+?,\s*p\.\s*\d+\]", answer_clean))
        is_refusal = REFUSAL_PHRASE in answer_low

        if test["type"] == "grounded":
            missing_terms = [t for t in test["must_contain"] if t.lower() not in answer_low]
            fact_ok = len(missing_terms) == 0
            passed = fact_ok and has_citation and not is_refusal
            note = "OK" if passed else f"missing={missing_terms}, citation={has_citation}, refused={is_refusal}"
        else:
            passed = is_refusal
            note = "OK (properly refused)" if passed else "FAIL (should have refused)"

        results.append(
            {
                "id": test["id"],
                "type": test["type"],
                "status": "PASS" if passed else "FAIL",
                "model": llm_model,
                "top_k": top_k,
                "has_citation": has_citation,
                "is_refusal": is_refusal,
                "note": note,
                "question": test["question"],
                "answer": answer_clean.replace("\n", " "),
            }
        )

        if progress_bar:
            progress_bar.progress(idx / total)

    return pd.DataFrame(results)


# ---------------------------------------------------------
# Privacy Guardrails Helpers (Tab 5)
# ---------------------------------------------------------
def redact_sensitive_text(text: str) -> RedactionResult:
    """Deterministically mask PII and confidential pharma IDs with reversible tokens."""
    sanitized = text
    counts: Dict[str, int] = {}
    token_map: Dict[str, str] = {}
    counters: Dict[str, int] = {}

    for label, pattern in PII_PATTERNS:
        def _replace(match: re.Match, lbl: str = label) -> str:
            original = match.group(0)
            if lbl == "PATIENT_NAME" and match.lastindex:
                name = match.group(1)
                counters[lbl] = counters.get(lbl, 0) + 1
                token = f"[{lbl}_{counters[lbl]}]"
                counts[lbl] = counts.get(lbl, 0) + 1
                token_map[token] = name
                return original.replace(name, token)

            counters[lbl] = counters.get(lbl, 0) + 1
            token = f"[{lbl}_{counters[lbl]}]"
            counts[lbl] = counts.get(lbl, 0) + 1
            token_map[token] = original
            return token

        sanitized = re.sub(pattern, _replace, sanitized)

    return RedactionResult(
        sanitized_text=sanitized,
        redacted_counts=counts,
        token_map=token_map,
    )


def restore_tokens(text: str, token_map: Dict[str, str]) -> str:
    """Restore original values locally AFTER the LLM responds."""
    restored = text
    for token, original in token_map.items():
        restored = restored.replace(token, original)
    return restored


# ---------------------------------------------------------
# Agent Workflow Helpers (Tab 6)
# ---------------------------------------------------------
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


def run_pharma_agent(
    user_query: str,
    model_name: str,
    embedding_model: str,
    top_k: int,
    max_steps: int = 5,
) -> tuple[str, list[dict]]:
    """Run a local multi-step tool-calling compliance agent."""
    @tool
    def search_regulatory_docs(query: str) -> str:
        """Search the local confidential EMA/FDA PDF index (ChromaDB) for facts and citations."""
        vectorstore = load_vectorstore(embedding_model)
        if vectorstore is None:
            return "ERROR: Local ChromaDB index not found. Click Rebuild Index first."
        docs = vectorstore.as_retriever(search_kwargs={"k": top_k}).invoke(query)
        return format_docs(docs) if docs else "No relevant documents found."

    tools = [search_regulatory_docs, calculate_fda_penalty, draft_compliance_email]
    tool_map = {t.name: t for t in tools}

    llm = ChatOllama(model=model_name, temperature=0).bind_tools(tools)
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

    trace = []
    for step in range(1, max_steps + 1):
        response = llm.invoke(messages)
        messages.append(response)

        if not response.tool_calls:
            return response.content, trace

        for tc in response.tool_calls:
            name = tc["name"]
            args = tc["args"]
            tool_fn = tool_map.get(name)
            result = tool_fn.invoke(args) if tool_fn else f"Unknown tool: {name}"
            trace.append(
                {
                    "step": step,
                    "tool": name,
                    "args": str(args),
                    "result": str(result),
                }
            )
            messages.append(ToolMessage(content=str(result), tool_call_id=tc["id"]))

    return "Reached maximum agent steps without a final answer.", trace


# ---------------------------------------------------------
# Sidebar: Documents, Models & Indexing
# ---------------------------------------------------------
with st.sidebar:
    st.title("Pharma AI Control")
    st.caption("100% local execution via Ollama & ChromaDB")

    st.subheader("1. Local Models")
    llm_model = st.text_input("LLM Model (Ollama)", value=DEFAULT_LLM_MODEL)
    embedding_model = st.text_input(
        "Embedding Model (Ollama)", value=DEFAULT_EMBEDDING_MODEL
    )
    top_k = st.slider("Retrieved Chunks (k)", min_value=1, max_value=12, value=DEFAULT_TOP_K)

    st.divider()

    st.subheader("2. Confidential PDFs")
    uploaded_files = st.file_uploader(
        "Upload PDFs into ./data",
        type=["pdf"],
        accept_multiple_files=True,
    )
    if uploaded_files:
        saved_count = 0
        for uf in uploaded_files:
            dest = PDF_FOLDER / uf.name
            if not dest.exists():
                dest.write_bytes(uf.getbuffer())
                saved_count += 1
        if saved_count:
            st.success(f"Saved {saved_count} new PDF(s) to ./data. Click Rebuild Index.")

    pdf_files = list_pdf_files()
    st.write(f"**Files in `./data` ({len(pdf_files)}):**")
    if pdf_files:
        for p in pdf_files[:15]:
            st.text(f"- {p.relative_to(PDF_FOLDER)}")
        if len(pdf_files) > 15:
            st.caption(f"...and {len(pdf_files) - 15} more PDF(s).")
    else:
        st.info("No PDFs yet. Upload above or drop files into `./data`.")

    if st.button("Rebuild Index", use_container_width=True, type="primary"):
        progress_bar = st.progress(0)
        status_text = st.empty()
        ok, msg = rebuild_index(embedding_model, progress_bar, status_text)
        status_text.empty()
        if ok:
            st.success(msg)
        else:
            progress_bar.empty()
            st.error(msg)

    index_ready = CHROMA_DIR.exists() and any(CHROMA_DIR.iterdir())
    if index_ready:
        st.caption("Local ChromaDB index is ready.")
    else:
        st.caption("No index built yet. Click **Rebuild Index**.")

    st.divider()
    if st.button("Clear Chat History", use_container_width=True):
        st.session_state.messages = []
        st.rerun()


# ---------------------------------------------------------
# Main Workspace: Six Tabs
# ---------------------------------------------------------
st.title("Confidential Pharma AI Workbench")
st.caption("Zero external API calls — all RAG, extraction, comparison, evals, privacy redaction, and agent workflows run locally.")

tab_rag, tab_extract, tab_compare, tab_eval, tab_privacy, tab_agent = st.tabs(
    [
        "Document Q&A (RAG)",
        "Structured PDF Extraction",
        "Document Comparison",
        "AI Evals",
        "Privacy Guardrails",
        "Agent Workflow",
    ]
)

# ===== TAB 1: RAG Q&A =====
with tab_rag:
    st.caption(
        "Answers are grounded strictly in your local `./data` folder with inline "
        "`[filename.pdf, p. X]` citations."
    )

    if "messages" not in st.session_state:
        st.session_state.messages = []

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("sources"):
                with st.expander("View retrieved source excerpts"):
                    for s in msg["sources"]:
                        st.markdown(f"**[{s['filename']}, p. {s['page']}]**")
                        st.text(s["snippet"])

    if prompt_text := st.chat_input("Ask a question about your SOPs or PDFs..."):
        st.session_state.messages.append({"role": "user", "content": prompt_text})
        with st.chat_message("user"):
            st.markdown(prompt_text)

        with st.chat_message("assistant"):
            vectorstore = load_vectorstore(embedding_model)
            if vectorstore is None:
                reply = (
                    "No local index found yet. Add PDFs in the sidebar and click "
                    "**Rebuild Index** first."
                )
                st.warning(reply)
                st.session_state.messages.append({"role": "assistant", "content": reply})
            else:
                with st.spinner(f"Searching PDFs and querying {llm_model}..."):
                    try:
                        answer, retrieved_docs = ask_question(
                            vectorstore=vectorstore,
                            question=prompt_text,
                            llm_model=llm_model,
                            top_k=top_k,
                        )
                        st.markdown(answer)

                        sources_meta = []
                        for d in retrieved_docs:
                            fname = os.path.basename(d.metadata.get("source", "unknown.pdf"))
                            page_raw = d.metadata.get("page", 0)
                            display_page = (
                                page_raw + 1 if isinstance(page_raw, int) else page_raw
                            )
                            sources_meta.append(
                                {
                                    "filename": fname,
                                    "page": display_page,
                                    "snippet": d.page_content[:500]
                                    + ("..." if len(d.page_content) > 500 else ""),
                                }
                            )

                        if sources_meta:
                            with st.expander("View retrieved source excerpts"):
                                for s in sources_meta:
                                    st.markdown(f"**[{s['filename']}, p. {s['page']}]**")
                                    st.text(s["snippet"])

                        st.session_state.messages.append(
                            {
                                "role": "assistant",
                                "content": answer,
                                "sources": sources_meta,
                            }
                        )
                    except Exception as exc:
                        err_msg = f"Error running local query: {exc}"
                        st.error(err_msg)
                        st.session_state.messages.append(
                            {"role": "assistant", "content": err_msg}
                        )

# ===== TAB 2: STRUCTURED PDF EXTRACTION =====
with tab_extract:
    st.subheader("Extract Regulatory PDF -> Structured CSV")
    st.caption(
        "Uses deterministic regex for header metadata, `pdfplumber` for table columns, "
        "and Pydantic schema enforcement on your local Ollama model."
    )

    if not pdf_files:
        st.info("No PDFs found in `./data`. Upload a PDF in the sidebar first.")
    else:
        pdf_options = {str(p.relative_to(PDF_FOLDER)): p for p in pdf_files}
        default_idx = 0
        for idx, name in enumerate(pdf_options.keys()):
            if "albendazole-article-82-referral-annex-i_en" in name.lower():
                default_idx = idx
                break

        col1, col2 = st.columns([3, 1])
        with col1:
            selected_label = st.selectbox(
                "Select PDF to extract from `./data`",
                options=list(pdf_options.keys()),
                index=default_idx,
                key="extract_pdf_select",
            )
        with col2:
            max_pages = st.number_input(
                "Pages to process",
                min_value=1,
                max_value=30,
                value=3,
                step=1,
                key="extract_max_pages",
            )

        if st.button("Run Structured Extraction", type="primary"):
            selected_pdf = pdf_options[selected_label]
            progress_bar = st.progress(0)
            status_text = st.empty()
            try:
                df = extract_pdf_to_dataframe(
                    pdf_path=str(selected_pdf),
                    max_pages=int(max_pages),
                    model_name=llm_model,
                    progress_bar=progress_bar,
                    status_text=status_text,
                )
                status_text.empty()
                st.session_state["extracted_df"] = df
                st.session_state["extracted_source"] = Path(selected_label).stem
                if df.empty:
                    st.warning("No product entries found in the selected pages.")
                else:
                    st.success(f"Extracted {len(df)} clean product row(s).")
            except Exception as exc:
                status_text.empty()
                progress_bar.empty()
                st.error(f"Extraction failed: {exc}")

        if "extracted_df" in st.session_state and not st.session_state["extracted_df"].empty:
            df = st.session_state["extracted_df"]
            st.dataframe(df, use_container_width=True)

            csv_bytes = df.to_csv(index=False).encode("utf-8")
            download_name = f"{st.session_state.get('extracted_source', 'extracted')}_products.csv"
            st.download_button(
                label="Download CSV",
                data=csv_bytes,
                file_name=download_name,
                mime="text/csv",
            )

# ===== TAB 3: DOCUMENT COMPARISON =====
with tab_compare:
    st.subheader("Compare Two Regulatory PDFs (Change Detection)")
    st.caption(
        "Combines a deterministic line-by-line diff (`difflib`) with a local LLM "
        "executive summary and compliance impact table."
    )

    if len(pdf_files) < 2:
        st.info("Add at least two PDFs to `./data` to run a comparison.")
    else:
        pdf_options = {str(p.relative_to(PDF_FOLDER)): p for p in pdf_files}
        option_keys = list(pdf_options.keys())

        default_a = 0
        default_b = 1 if len(option_keys) > 1 else 0
        for idx, name in enumerate(option_keys):
            low = name.lower()
            if "tecovirimat-siga-article-20-procedure-product-information" in low:
                default_a = idx
            elif "tecovirimat-siga-product-information-approved-chmp" in low:
                default_b = idx

        c1, c2, c3 = st.columns([2, 2, 1])
        with c1:
            doc_a_label = st.selectbox(
                "Document A (Baseline / Older)",
                options=option_keys,
                index=default_a,
                key="compare_doc_a",
            )
        with c2:
            doc_b_label = st.selectbox(
                "Document B (Updated / Newer)",
                options=option_keys,
                index=default_b,
                key="compare_doc_b",
            )
        with c3:
            compare_pages = st.number_input(
                "Pages to compare",
                min_value=1,
                max_value=20,
                value=4,
                step=1,
                key="compare_max_pages",
            )

        if st.button("Compare Documents", type="primary"):
            with st.spinner(f"Running diff and analyzing changes with {llm_model}..."):
                try:
                    report, diff_text = compare_pdfs_locally(
                        pdf_a=str(pdf_options[doc_a_label]),
                        pdf_b=str(pdf_options[doc_b_label]),
                        max_pages=int(compare_pages),
                        model_name=llm_model,
                    )
                    st.session_state["compare_report"] = report
                    st.session_state["compare_diff"] = diff_text
                    st.success("Comparison complete.")
                except Exception as exc:
                    st.error(f"Comparison failed: {exc}")

        if "compare_report" in st.session_state:
            report: DocComparisonReport = st.session_state["compare_report"]
            diff_text: str = st.session_state.get("compare_diff", "")

            st.markdown("### Executive Summary")
            st.write(report.overall_summary)

            if report.changes:
                st.markdown("### Key Substantive Changes")
                changes_df = pd.DataFrame([c.model_dump() for c in report.changes])
                st.dataframe(changes_df, use_container_width=True)

                st.download_button(
                    label="Download Change Report CSV",
                    data=changes_df.to_csv(index=False).encode("utf-8"),
                    file_name="regulatory_change_report.csv",
                    mime="text/csv",
                )
            else:
                st.info("No substantive changes reported by the model.")

            with st.expander("View Raw Deterministic Line Diff"):
                st.code(diff_text, language="diff")

# ===== TAB 4: AI EVALS =====
with tab_eval:
    st.subheader("Automated RAG Evaluation Scorecard")
    st.caption(
        f"Runs {len(GOLDEN_TESTS)} golden test cases (FDA prose, EMA tables, and "
        f"out-of-scope refusal guards) using the current sidebar settings "
        f"(`model={llm_model}`, `top_k={top_k}`)."
    )

    with st.expander("View Golden Test Suite"):
        st.dataframe(
            pd.DataFrame(GOLDEN_TESTS),
            use_container_width=True,
        )

    if st.button("Run Evaluation Suite", type="primary"):
        vectorstore = load_vectorstore(embedding_model)
        if vectorstore is None:
            st.warning(
                "No local index found yet. Add PDFs in the sidebar and click "
                "**Rebuild Index** first."
            )
        else:
            progress_bar = st.progress(0)
            status_text = st.empty()
            try:
                eval_df = run_rag_eval_suite(
                    vectorstore=vectorstore,
                    llm_model=llm_model,
                    top_k=top_k,
                    progress_bar=progress_bar,
                    status_text=status_text,
                )
                status_text.empty()
                st.session_state["eval_df"] = eval_df
            except Exception as exc:
                status_text.empty()
                progress_bar.empty()
                st.error(f"Evaluation failed: {exc}")

    if "eval_df" in st.session_state and not st.session_state["eval_df"].empty:
        eval_df = st.session_state["eval_df"]
        total_tests = len(eval_df)
        passed_tests = int((eval_df["status"] == "PASS").sum())
        score_pct = (passed_tests / total_tests) * 100

        grounded_df = eval_df[eval_df["type"] == "grounded"]
        citation_pct = (
            (grounded_df["has_citation"].sum() / len(grounded_df)) * 100
            if not grounded_df.empty
            else 0.0
        )

        refusal_df = eval_df[eval_df["type"] == "refusal"]
        refusal_pct = (
            (refusal_df["is_refusal"].sum() / len(refusal_df)) * 100
            if not refusal_df.empty
            else 0.0
        )

        m1, m2, m3 = st.columns(3)
        m1.metric("Overall Pass Rate", f"{passed_tests}/{total_tests} ({score_pct:.1f}%)")
        m2.metric("Citation Rate (Grounded)", f"{citation_pct:.1f}%")
        m3.metric("Refusal Accuracy (Out-of-Scope)", f"{refusal_pct:.1f}%")

        st.dataframe(eval_df, use_container_width=True)

        st.download_button(
            label="Download Eval Scorecard CSV",
            data=eval_df.to_csv(index=False).encode("utf-8"),
            file_name="eval_results.csv",
            mime="text/csv",
        )

# ===== TAB 5: PRIVACY GUARDRAILS =====
with tab_privacy:
    st.subheader("Pre-LLM Privacy Guardrails & PII Redaction")
    st.caption(
        "Deterministically masks emails, phone numbers, subject IDs, DOBs, internal compound "
        "codes, and patient/doctor names with reversible tokens BEFORE the LLM sees the text."
    )

    default_note = (
        "Patient John Smith (SUBJ-40921, DOB: 04/12/1984) reported mild nausea "
        "after receiving Compound MK-3475 during Phase II follow-up. "
        "Notify Dr. Elena Rostova at e.rostova@sponsor-pharma.com or +41-44-555-0192."
    )

    raw_input = st.text_area(
        "Input text (clinical note, email, or query containing sensitive data)",
        value=default_note,
        height=120,
        key="privacy_raw_input",
    )

    privacy_instruction = st.text_input(
        "Instruction for local LLM",
        value="Summarize the following clinical note concisely in 2 sentences, preserving all bracketed placeholder tokens exactly as written.",
        key="privacy_instruction",
    )

    if st.button("Redact & Run Local LLM", type="primary"):
        if not raw_input.strip():
            st.warning("Enter some text to test redaction.")
        else:
            redaction = redact_sensitive_text(raw_input)
            st.session_state["privacy_result"] = redaction
            with st.spinner(f"Querying {llm_model} with redacted text only..."):
                try:
                    llm = ChatOllama(model=llm_model, temperature=0)
                    response = llm.invoke(
                        f"{privacy_instruction}\n\n{redaction.sanitized_text}"
                    )
                    st.session_state["privacy_llm_raw"] = response.content
                    st.session_state["privacy_llm_restored"] = restore_tokens(
                        response.content, redaction.token_map
                    )
                except Exception as exc:
                    st.error(f"Local LLM call failed: {exc}")

    if "privacy_result" in st.session_state:
        redaction: RedactionResult = st.session_state["privacy_result"]

        col_a, col_b = st.columns(2)
        with col_a:
            st.markdown("**Redacted Text Sent to LLM**")
            st.text_area(
                label="Redacted Text Sent to LLM",
                value=redaction.sanitized_text,
                height=250,
                label_visibility="collapsed",
                key="privacy_redacted_preview",
            )
        with col_b:
            st.markdown("**Redaction Audit Counts**")
            if redaction.redacted_counts:
                audit_df = pd.DataFrame(
                    [
                        {"category": k, "count": v}
                        for k, v in redaction.redacted_counts.items()
                    ]
                )
                st.dataframe(audit_df, use_container_width=True, hide_index=True)
            else:
                st.info("No sensitive patterns detected.")

        if "privacy_llm_raw" in st.session_state:
            st.markdown("### LLM Output (No PII Exposed)")
            st.write(st.session_state["privacy_llm_raw"])

            st.markdown("### Locally Restored Output")
            st.write(st.session_state["privacy_llm_restored"])

# ===== TAB 6: AGENT WORKFLOW =====
with tab_agent:
    st.subheader("Multi-Step Compliance Agent (Local Tool Calling)")
    st.caption(
        "Gives your local Ollama model three deterministic tools: "
        "`search_regulatory_docs`, `calculate_fda_penalty`, and `draft_compliance_email`."
    )

    default_agent_prompt = (
        "Check our FDA ClinicalTrials.gov guidance for the statutory maximum daily civil money "
        "penalty after the 30-day period. Then calculate the total maximum penalty if a violation "
        "goes uncorrected for 15 extra days. Finally, draft an internal escalation email to "
        "qa-director@company.com summarizing the exposure with the citation."
    )

    agent_prompt = st.text_area(
        "Agent task",
        value=default_agent_prompt,
        height=120,
        key="agent_prompt_input",
    )

    if st.button("Run Agent Workflow", type="primary"):
        if not agent_prompt.strip():
            st.warning("Enter a task for the agent.")
        else:
            with st.spinner(f"Running tool-calling agent on {llm_model}..."):
                try:
                    final_answer, trace = run_pharma_agent(
                        user_query=agent_prompt,
                        model_name=llm_model,
                        embedding_model=embedding_model,
                        top_k=top_k,
                    )
                    st.session_state["agent_answer"] = final_answer
                    st.session_state["agent_trace"] = trace
                except Exception as exc:
                    st.error(f"Agent execution failed: {exc}")

    if "agent_answer" in st.session_state:
        trace = st.session_state.get("agent_trace", [])
        if trace:
            with st.expander(f"View Tool Call Trace ({len(trace)} step(s))", expanded=True):
                for item in trace:
                    st.markdown(f"**Step {item['step']}: `{item['tool']}`**")
                    st.code(f"Args: {item['args']}\n\nResult:\n{item['result'][:1000]}", language="text")

        st.markdown("### Final Agent Response")
        st.markdown(st.session_state["agent_answer"])