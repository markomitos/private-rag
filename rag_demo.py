"""
Local Confidential Pharma RAG Demo
----------------------------------
100% local document Q&A over a folder of real PDF files.
Zero data leaves your machine.

Quick start:
  1. Ensure Ollama is running locally (https://ollama.com)
  2. Pull models:
       ollama pull qwen3:8b
       ollama pull bge-m3
  3. Install dependencies:
       pip install langchain langchain-community langchain-chroma langchain-ollama chromadb pypdf
  4. Run once to create the ./data folder:
       python pharma_rag_demo.py
  5. Drop your PDFs into ./data and run again:
       python pharma_rag_demo.py
  6. Anytime you add, update, or remove PDFs, rebuild the index:
       python pharma_rag_demo.py --rebuild
"""

import argparse
import os
import shutil
import sys
from pathlib import Path

from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Configuration
PDF_FOLDER = Path("./data")
CHROMA_DIR = Path("./pharma_chroma_db")
EMBEDDING_MODEL = "bge-m3"
LLM_MODEL = "qwen3:8b"  # Swap for e.g. "qwen3:30b" on 32GB+ unified memory Macs
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150
TOP_K = 4


def ensure_pdf_folder() -> list[Path]:
    """Create the ./data folder if missing and return any PDF files inside."""
    PDF_FOLDER.mkdir(parents=True, exist_ok=True)
    return sorted(PDF_FOLDER.rglob("*.pdf"))


def build_or_load_vectorstore(rebuild: bool = False) -> Chroma:
    """Load existing local ChromaDB index or build it from PDFs in ./data."""
    embeddings = OllamaEmbeddings(model=EMBEDDING_MODEL)

    if rebuild and CHROMA_DIR.exists():
        print(f"Removing existing index at {CHROMA_DIR} ...")
        shutil.rmtree(CHROMA_DIR)

    if CHROMA_DIR.exists() and any(CHROMA_DIR.iterdir()):
        print(f"Loading existing vector database from {CHROMA_DIR} ...")
        return Chroma(
            persist_directory=str(CHROMA_DIR),
            embedding_function=embeddings,
        )

    pdf_files = ensure_pdf_folder()
    if not pdf_files:
        print(f"No PDF files found in {PDF_FOLDER.resolve()}")
        print("Add one or more PDF files to that folder and run this script again.")
        sys.exit(0)

    print(f"Found {len(pdf_files)} PDF(s) in {PDF_FOLDER}:")
    for p in pdf_files:
        print(f"  - {p.relative_to(PDF_FOLDER)}")

    print("\nExtracting text from PDFs ...")
    loader = PyPDFDirectoryLoader(str(PDF_FOLDER), recursive=True)
    docs = loader.load()
    print(f"Loaded {len(docs)} page(s).")

    print("Splitting into overlapping chunks ...")
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(docs)
    print(f"Created {len(chunks)} chunk(s).")

    print(f"Embedding and saving to {CHROMA_DIR} using '{EMBEDDING_MODEL}' ...")
    vectorstore = Chroma(
        persist_directory=str(CHROMA_DIR),
        embedding_function=embeddings,
    )

    BATCH_SIZE = 32  # Small batch keeps Ollama from hitting EOF/OOM
    total = len(chunks)
    for i in range(0, total, BATCH_SIZE):
        batch = chunks[i: i + BATCH_SIZE]
        # Skip empty/whitespace-only chunks that can break tokenizers
        batch = [c for c in batch if c.page_content and c.page_content.strip()]
        if not batch:
            continue
        vectorstore.add_documents(batch)
        print(f"  Indexed {min(i + BATCH_SIZE, total)} / {total} chunks", end="\r")

    print("\nIndexing complete!\n")
    return vectorstore


def format_docs(retrieved_docs) -> str:
    """Format retrieved chunks with clean filename and 1-based page numbers."""
    formatted = []
    for d in retrieved_docs:
        source_path = d.metadata.get("source", "unknown.pdf")
        filename = os.path.basename(source_path)
        page_num = d.metadata.get("page", 0)
        # PyPDF uses 0-indexed pages
        display_page = page_num + 1 if isinstance(page_num, int) else page_num
        formatted.append(f"[{filename}, p. {display_page}]\n{d.page_content}")
    return "\n\n---\n\n".join(formatted)


def create_rag_chain(vectorstore: Chroma):
    """Build the grounded LangChain Q&A pipeline."""
    retriever = vectorstore.as_retriever(search_kwargs={"k": TOP_K})
    llm = ChatOllama(model=LLM_MODEL, temperature=0)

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

    return (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
    )


def main():
    parser = argparse.ArgumentParser(
        description="100% local RAG demo over a folder of PDF documents."
    )
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Re-index all PDFs in ./data and overwrite the local ChromaDB index.",
    )
    args = parser.parse_args()

    ensure_pdf_folder()
    vectorstore = build_or_load_vectorstore(rebuild=args.rebuild)
    rag_chain = create_rag_chain(vectorstore)

    print("=" * 60)
    print(f"Local Pharma RAG Demo Ready  |  LLM: {LLM_MODEL}")
    print(f"Document folder: {PDF_FOLDER.resolve()}")
    print("Type your question and press Enter (or 'exit' to quit).")
    print("=" * 60)

    while True:
        try:
            question = input("\nQuestion> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break

        if not question:
            continue
        if question.lower() in {"exit", "quit", "q"}:
            print("Exiting.")
            break

        print("\nSearching documents and generating answer...")
        response = rag_chain.invoke(question)
        print("\nAnswer:")
        print(response.content)


if __name__ == "__main__":
    main()
