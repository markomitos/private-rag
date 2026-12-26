# private-rag

100% local AI workbench for working with confidential pharmaceutical documents (SOPs, EMA referrals, and FDA guidance). All document parsing, embedding, vector search, extraction, comparison, evaluation, PII redaction, and tool-calling workflows run locally via Ollama and ChromaDB—no data leaves your machine.

## Features (Streamlit Web UI — 6 Tabs)

1. **Document Q&A (RAG):** Chat with PDFs in `./data` using strict `[filename.pdf, p. X]` inline citations, expandable source excerpts, and out-of-scope refusal guardrails.
2. **Structured PDF Extraction:** Convert multi-page regulatory PDF tables (e.g., EMA Annex I) into clean, downloadable CSV files using hybrid deterministic regex (header metadata), `pdfplumber` (table column boundaries), and Pydantic structured outputs.
3. **Document Comparison:** Compare two PDF versions side-by-side (e.g., older vs. updated regulatory filings) with a deterministic `difflib` unified diff and a structured compliance-impact change report.
4. **AI Evals:** Run an automated golden test suite (grounded FDA/EMA questions and out-of-scope refusal guards) to measure pass rate, citation rate, and refusal accuracy across models and `top_k` values.
5. **Privacy Guardrails:** Deterministically mask PII and confidential identifiers (names, emails, phones, subject IDs, DOBs, internal compound codes) with reversible tokens before text is sent to the LLM, with optional local token restoration and audit counts.
6. **Agent Workflow:** Multi-step local tool-calling agent combining ChromaDB search (`search_regulatory_docs`), exact Python penalty math (`calculate_fda_penalty`), and human-in-the-loop email drafting (`draft_compliance_email`).

## Quick Start

### 1. Ensure Ollama is running locally
Download and start [Ollama](https://ollama.com).

### 2. Pull the local models
```bash
ollama pull qwen3:8b
ollama pull bge-m3
```
*(Optional: On machines with 32 GB+ unified memory such as a MacBook Pro M5 Pro/Max, you can swap `qwen3:8b` for a larger model like `qwen3:30b`.)*

### 3. Set up a virtual environment & install dependencies
```bash
python3 -m venv .venv
source .venv/bin/activate      # On Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt pdfplumber
```

If installing manually instead of using `requirements.txt`:
```bash
python -m pip install streamlit langchain langchain-community langchain-chroma langchain-ollama chromadb pypdf pdfplumber "cryptography>=3.1" pandas pydantic
```
**Note:** `cryptography>=3.1` is required to read AES-protected PDFs commonly issued by the EMA and FDA.

### 4. Add your PDFs
Drop your PDF files (subfolders are supported) into `./data`, or upload them via the Streamlit sidebar.

### 5. Run the Workbench
```bash
streamlit run pharma_rag_app.py
```
Click **Rebuild Index** in the sidebar whenever you add, update, or remove PDFs in `./data`.

## Standalone CLI Scripts

| Script | Purpose | Command |
| :--- | :--- | :--- |
| `rag_demo.py` | CLI RAG Q&A and batched ChromaDB indexing | `python rag_demo.py --rebuild` |
| `extract_to_csv.py` | Hybrid regex + `pdfplumber` + Pydantic PDF-to-CSV extractor | `python extract_to_csv.py` |
| `compare_docs.py` | Deterministic line diff + LLM regulatory change report | `python compare_docs.py` |
| `eval_rag.py` | Automated 7-test golden evaluation suite (`eval_results.csv`) | `python eval_rag.py` |
| `privacy_guard.py` | Pre-LLM PII redaction with reversible token restoration | `python privacy_guard.py` |
| `pharma_agent.py` | Multi-step local tool-calling compliance agent | `python pharma_agent.py` |

## Example Outputs

### Grounded Regulatory Q&A (FDA Guidance)
```text
Question> What is the statutory maximum civil money penalty per day if a violation isn't corrected within 30 days?

Answer:
The statutory maximum civil money penalty per day for a violation not corrected within 30 days is $10,000. This is specified under section 303(f)(3)(B) of the FD&C Act, which imposes an additional penalty of not more than $10,000 for each day the violation continues after the 30-day period [01 - ClinicalTrials.gov- FDA Final Guidance__2018-924_.pdf, p. 12].
```

### Out-of-Scope / Hallucination Guardrail
```text
Question> What is the recommended dosage of Compound X-102 for pediatric patients?

Answer:
I cannot find this in the approved documents.
```

### Automated Eval Benchmark (`qwen3:8b`)
- `top_k=4`: **6/7 passed (85.7%)** — `EMA-02` missed `100 mg/ml` because the table chunk ranked outside the top 4.
- `top_k=8`: **7/7 passed (100.0%)** — 100% citation rate on grounded tests and 100% refusal accuracy on out-of-scope tests.

## "Buy vs. Build vs. Prompt" Adoption Framework

| Approach | When to Use It | Typical Year 1 Cost (15-Person Team) | Example |
| :--- | :--- | :--- | :--- |
| Off-the-Shelf SaaS AI | Fast PoC, standard office docs, no custom workflows | Per-seat SaaS subscription | Summarizing emails, policy Q&A |
| Prompting + Long-Context | 1–2 short PDFs that rarely change (no RAG needed) | Pay-per-token only | Summarizing one 12-page guidance |
| RAG (Cloud API or Local) | Large, changing libraries requiring exact citations | ~$4,000–$8,500 (Cloud API) / $10,000–$20,000+ (Local GPU) | 383-PDF EMA/FDA regulatory workbench |
| Deterministic Code / ML | Exact math, strict rules, repeatable parsing/redaction | ~$0 per run (CPU) | Regex headers, `difflib`, penalty math, PII scrubbing |

## Notes & Troubleshooting
- **Large document sets:** Embedding is batched (32 chunks at a time) to prevent Ollama from hitting memory/tokenize `EOF` errors.
- **Python environment mismatches:** Always install with `python -m pip install ...` inside your activated `.venv` rather than bare `pip`.
- **Table-heavy PDFs:** Standard `pypdf` extraction works well for prose guidance (FDA); dense multi-column tables (EMA Annex I) use `pdfplumber` in Tab 2 / `extract_to_csv.py`.
- **EMA header metadata:** Some consolidated annex PDFs (e.g., `annex-i-ii-iii_en.pdf`) omit the procedure number and legal basis from page 1. Leaving those fields blank when absent is expected, non-hallucinated behavior.