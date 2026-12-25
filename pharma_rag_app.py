"""
Local Confidential Pharma RAG Demo — Streamlit Web UI
-----------------------------------------------------
A 100% local Streamlit web interface that wraps your ./data PDF RAG demo.
Upload PDFs directly in the browser or drop them into ./data/, rebuild the local
ChromaDB index with one click (batched for large folders), and ask questions with
inline [filename.pdf, p. X] citations. Zero data leaves your machine.

Quick start:
  1. Ensure Ollama is running locally (https://ollama.com)
  2. Pull models:
       ollama pull qwen3:8b
       ollama pull bge-m3
  3. Install dependencies:
       python -m pip install -r requirements.txt
  4. Run the web app:
       streamlit run pharma_rag_app.py
"""

import os
import shutil
from pathlib import Path

import streamlit as st
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Default Configuration
PDF_FOLDER = Path("./data")
CHROMA_DIR = Path("./pharma_chroma_db")
DEFAULT_EMBEDDING_MODEL = "bge-m3"
DEFAULT_LLM_MODEL = "qwen3:8b"
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150
DEFAULT_TOP_K = 4
BATCH_SIZE = 32  # Small batch keeps Ollama from hitting EOF/OOM on large PDF sets

# Page setup
st.set_page_config(
    page_title="Local Pharma RAG Demo",
    page_icon="💊",
    layout="wide",
)

# Ensure ./data exists
PDF_FOLDER.mkdir(parents=True, exist_ok=True)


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
# Sidebar: Documents, Models & Indexing
# ---------------------------------------------------------
with st.sidebar:
    st.title("💊 Pharma RAG Control")
    st.caption("100% local execution via Ollama & ChromaDB")

    st.subheader("1. Local Models")
    llm_model = st.text_input("LLM Model (Ollama)", value=DEFAULT_LLM_MODEL)
    embedding_model = st.text_input(
        "Embedding Model (Ollama)", value=DEFAULT_EMBEDDING_MODEL
    )
    top_k = st.slider("Retrieved Chunks (k)", min_value=1, max_value=10, value=DEFAULT_TOP_K)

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
            st.text(f"• {p.relative_to(PDF_FOLDER)}")
        if len(pdf_files) > 15:
            st.caption(f"...and {len(pdf_files) - 15} more PDF(s).")
    else:
        st.info("No PDFs yet. Upload above or drop files into `./data`.")

    if st.button("🔄 Rebuild Index", use_container_width=True, type="primary"):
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
        st.caption("✅ Local ChromaDB index is ready.")
    else:
        st.caption("⚠️ No index built yet. Click **Rebuild Index**.")

    st.divider()
    if st.button("Clear Chat History", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

# ---------------------------------------------------------
# Main Chat Area
# ---------------------------------------------------------
st.title("Confidential Pharma Document Q&A")
st.caption(
    "Answers are grounded strictly in your local `./data` folder with inline "
    "`[filename.pdf, p. X]` citations. Zero external API calls."
)

if "messages" not in st.session_state:
    st.session_state.messages = []

# Render previous chat messages
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander("View retrieved source excerpts"):
                for s in msg["sources"]:
                    st.markdown(f"**[{s['filename']}, p. {s['page']}]**")
                    st.text(s["snippet"])

# Handle new question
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
                        display_page = page_raw + 1 if isinstance(page_raw, int) else page_raw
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
