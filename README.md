# private-rag
100% local RAG (Retrieval-Augmented Generation) demo focused on working with private and confidential documents (e.g., pharmaceutical SOPs, EMA referrals, and FDA guidance). All document parsing, embedding, and LLM inference run locally via Ollama and ChromaDB—no data leaves your machine.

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
python -m pip install -r requirements.txt
```
*(If installing manually instead of using `requirements.txt`:)*
```bash
python -m pip install streamlit langchain langchain-community langchain-chroma langchain-ollama chromadb pypdf "cryptography>=3.1"
```
> **Note:** `cryptography>=3.1` is required to read AES-protected PDFs commonly issued by the EMA and FDA.

### 4. Add your PDFs
Drop your PDF files (subfolders are supported) into `./data`.

### 5. Run the demo

**CLI version:**
```bash
python rag_demo.py
```

**Streamlit web UI:**
```bash
streamlit run pharma_rag_app.py
```

### 6. Rebuild the index after document changes
Anytime you add, update, or remove PDFs in `./data`, rebuild the local ChromaDB vector store:
```bash
python rag_demo.py --rebuild
```
*(Or click **Rebuild Index** in the Streamlit sidebar.)*

---

## Example Output

### Grounded Regulatory Q&A (FDA Guidance)
```text
Question> What is the statutory maximum civil money penalty per day if a violation isn't corrected within 30 days?

Answer:
The statutory maximum civil money penalty per day for a violation not corrected within 30 days is **$10,000**. This is specified under section 303(f)(3)(B) of the FD&C Act, which imposes an additional penalty of not more than $10,000 for each day the violation continues after the 30-day period [01 - ClinicalTrials.gov- FDA Final Guidance__2018-924_.pdf, p. 12].
```

### Out-of-Scope / Hallucination Guardrail
```text
Question> What is the recommended dosage of Compound X-102 for pediatric patients?

Answer:
I cannot find this in the approved documents.
```

---

## Notes & Troubleshooting
* **Large document sets:** When indexing hundreds of PDFs (thousands of chunks), embedding is batched (e.g., 32 chunks at a time) to prevent Ollama from hitting memory/tokenize `EOF` errors.
* **Table-heavy PDFs:** Standard `pypdf` extraction works well for prose guidance (FDA), while dense multi-column tables (EMA Annex I) may benefit from a layout-aware parser such as `pdfplumber` or `Docling` in production.