import difflib
from pathlib import Path
from typing import List

import pdfplumber
from langchain_ollama import ChatOllama
from pydantic import BaseModel, Field


class ChangeItem(BaseModel):
    topic: str = Field(description="Section or topic affected (e.g., Dosages, Timeline, Safety Warning)")
    change_type: str = Field(description="One of: Added, Removed, Modified")
    summary: str = Field(description="Plain-language summary of what changed between Doc A and Doc B")
    compliance_impact: str = Field(description="Low, Medium, or High — whether teams must update SOPs/filings")


class DocComparisonReport(BaseModel):
    overall_summary: str = Field(description="2-3 sentence executive summary of the differences")
    changes: List[ChangeItem] = Field(default_factory=list, description="Key substantive changes found")


def extract_pdf_text(pdf_path: str, max_pages: int = 5) -> str:
    """Extract clean text from the first N pages of a PDF."""
    with pdfplumber.open(pdf_path) as pdf:
        pages = pdf.pages[:max_pages]
        return "\n\n".join(
            f"[Page {i}]\n{(p.extract_text() or '').strip()}"
            for i, p in enumerate(pages, start=1)
        )


def quick_line_diff(text_a: str, text_b: str, max_lines: int = 120) -> str:
    """Deterministic unified diff to highlight exact added/removed lines."""
    lines_a = text_a.splitlines()
    lines_b = text_b.splitlines()
    diff = list(difflib.unified_diff(lines_a, lines_b, fromfile="DOC_A", tofile="DOC_B", lineterm=""))
    return "\n".join(diff[:max_lines]) if diff else "No line-level differences detected."


def compare_regulatory_pdfs(
    pdf_a: str,
    pdf_b: str,
    max_pages: int = 5,
    model_name: str = "qwen3:8b",
):
    print(f"Reading Doc A: {Path(pdf_a).name}")
    text_a = extract_pdf_text(pdf_a, max_pages=max_pages)

    print(f"Reading Doc B: {Path(pdf_b).name}")
    text_b = extract_pdf_text(pdf_b, max_pages=max_pages)

    print("\n--- Deterministic Diff Preview ---")
    diff_preview = quick_line_diff(text_a, text_b, max_lines=40)
    print(diff_preview)

    print(f"\nRunning semantic comparison with {model_name}...")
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

    print("\n=== EXECUTIVE SUMMARY ===")
    print(report.overall_summary)
    print("\n=== KEY CHANGES ===")
    for idx, c in enumerate(report.changes, start=1):
        print(f"{idx}. [{c.change_type} | Impact: {c.compliance_impact}] {c.topic}")
        print(f"   {c.summary}")


if __name__ == "__main__":
    # Ready-to-run pair already in your ./data folder (EMA tecovirimat product info: older vs. updated)
    ema_dir = Path("./data/AI Model - training docs/Pharma/EMA")
    doc_a = ema_dir / "tecovirimat-siga-article-20-procedure-product-information_en.pdf"
    doc_b = ema_dir / "tecovirimat-siga-product-information-approved-chmp-26-march-2026-pending-endorsement-ec_en.pdf"

    if doc_a.exists() and doc_b.exists():
        compare_regulatory_pdfs(str(doc_a), str(doc_b), max_pages=4)
    else:
        print("Update doc_a and doc_b paths to any two PDF versions in ./data.")