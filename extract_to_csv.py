import csv
from pathlib import Path
from typing import List, Optional

from langchain_community.document_loaders import PyPDFLoader
from langchain_ollama import ChatOllama
from pydantic import BaseModel, Field
import pdfplumber
import re

# ---------------------------------------------------------
# 1. Define the Target Schema (Pydantic)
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
        description="Short pharmaceutical form only (e.g., Oral suspension). Do NOT repeat active substance or target species in parentheses."
    )


class EMAReferralExtraction(BaseModel):
    procedure_number: Optional[str] = Field(
        default=None,
        description="EMA procedure number if listed (e.g., EMA/REF/0000271819). Otherwise null."
    )
    legal_basis: Optional[str] = Field(
        default=None,
        description="Legal basis article/regulation cited (e.g., Article 82 of Regulation (EU) 2019/6). Do NOT put the document title here."
    )
    products: List[ProductEntry] = Field(
        default_factory=list,
        description="List of medicinal product entries found on the page. Return an empty list if there is no product table on this page."
    )


# ---------------------------------------------------------
# 2. Load a PDF & Run Structured Extraction Locally
# ---------------------------------------------------------
def extract_ema_header_metadata(pdf_path: str) -> tuple[str, str]:
    """Deterministically pull procedure_number and legal_basis from any page in the PDF."""
    with pdfplumber.open(pdf_path) as pdf:
        full_text = " ".join((p.extract_text() or "") for p in pdf.pages)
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

def extract_pdf_to_csv(
    pdf_path: str,
    output_csv: str = "extracted_products.csv",
    max_pages: int = 3,
    model_name: str = "qwen3:8b",
):
    print(f"Loading {pdf_path} (first {max_pages} pages for fast demo)...")
    loader = PyPDFLoader(pdf_path)
    pages = loader.load()[:max_pages]

    llm = ChatOllama(model=model_name, temperature=0)
    structured_llm = llm.with_structured_output(EMAReferralExtraction)

    # Carry-forward document-level metadata across pages
    doc_procedure_number = ""
    doc_legal_basis = ""
    all_rows = []

    doc_procedure_number, doc_legal_basis = extract_ema_header_metadata(pdf_path)
    print(f"Header metadata -> proc={doc_procedure_number!r}, legal={doc_legal_basis!r}")
    for i, page in enumerate(pages, start=1):
        print(f"Extracting structured data from page {i}/{len(pages)}...")
        page_text = read_page_with_tables(pdf_path, i - 1)
        prompt = (
            "Extract the regulatory metadata and every medicinal product entry from the "
            "following PDF page text.\n"
            "- Only populate procedure_number and legal_basis if explicitly stated on this page.\n"
            "- For marketing_authorisation_holder, include ONLY the company name (drop addresses).\n"
            "- For pharmaceutical_form, keep it short (e.g., 'Oral suspension').\n"
            "- If no products are listed on this page, return an empty products list.\n"
            "- CRITICAL: member_state is the country where the product is authorised (matching the language of product_name if unsure). NEVER take the country from the MAH's postal address (e.g., Barcelona, Spain belongs to the company address, NOT member_state).\n"
            "- Do NOT invent or guess any values.\n\n"
            f"PAGE TEXT:\n{page_text}"
        )

        result: EMAReferralExtraction = structured_llm.invoke(prompt)

        # Capture document-level metadata from the first page that provides it
        if not doc_procedure_number and result.procedure_number:
            doc_procedure_number = result.procedure_number.strip()
        if not doc_legal_basis and result.legal_basis:
            doc_legal_basis = result.legal_basis.strip()

        for item in result.products:
            # Skip empty / header-only rows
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

    if not all_rows:
        print("No product entries found in the selected pages.")
        return

    # Backfill document-level metadata on earlier rows if discovered on a later page
    for row in all_rows:
        if not row["procedure_number"]:
            row["procedure_number"] = doc_procedure_number
        if not row["legal_basis"]:
            row["legal_basis"] = doc_legal_basis

    fieldnames = [
        "page",
        "procedure_number",
        "legal_basis",
        "member_state",
        "product_name",
        "mah",
        "strength",
        "pharmaceutical_form",
    ]
    with open(output_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_rows)

    print(f"\nDone! Saved {len(all_rows)} clean product row(s) to {output_csv}")

import csv
from pathlib import Path

def batch_extract_ema_annexes(output_csv: str = "all_ema_products.csv", max_pages: int = 25):
    annex_pdfs = sorted(Path("./data").rglob("*annex-i*.pdf"))
    print(f"Found {len(annex_pdfs)} EMA Annex I PDF(s).")

    all_rows = []
    for pdf_path in annex_pdfs:
        print(f"\nProcessing: {pdf_path.name}")
        temp_csv = "_tmp_extract.csv"
        extract_pdf_to_csv(str(pdf_path), output_csv=temp_csv, max_pages=max_pages)

        if Path(temp_csv).exists():
            with open(temp_csv, encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    row["source_file"] = pdf_path.name
                    all_rows.append(row)
            Path(temp_csv).unlink()

    if not all_rows:
        print("No rows extracted.")
        return

    fieldnames = ["source_file", "page", "procedure_number", "legal_basis",
                  "member_state", "product_name", "mah", "strength", "pharmaceutical_form"]
    with open(output_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_rows)

    print(f"\nDone! Combined {len(all_rows)} rows into {output_csv}")

if __name__ == "__main__":

    sample_pdf = next(
        Path("./data").rglob("*albendazole*annex-i*.pdf"),
        None,
    )
    if sample_pdf is None:
        print("Could not find the albendazole Annex I PDF in ./data. Update sample_pdf path.")
    else:
        extract_pdf_to_csv(str(sample_pdf), max_pages=3)