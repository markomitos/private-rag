from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough


# ---------------------------------------------------------
# 1. Sample Confidential Pharma SOPs (In real life, use PyPDFLoader)
# ---------------------------------------------------------
docs = [
    Document(
        page_content=(
            "Section 4.2 Cold-Chain Storage: Compound X-102 must be stored between 2°C and 8°C. "
            "During transit, it can withstand a maximum temperature excursion of 15°C for no more "
            "than 4 hours. Any excursion exceeding 15°C or lasting longer than 4 hours requires "
            "immediate quarantine of the batch."
        ),
        metadata={"source": "SOP-ColdChain-v3.pdf", "page": 7},
    ),
    Document(
        page_content=(
            "Section 4.5 Escalation Protocol: If a cold-chain excursion exceeds the allowable threshold, "
            "the warehouse operator must notify the QA Manager and the Sponsor's Clinical Supply Lead "
            "within 24 hours via the Deviation Portal (Form QA-09)."
        ),
        metadata={"source": "SOP-ColdChain-v3.pdf", "page": 9},
    ),
    Document(
        page_content=(
            "Section 2.1 Stability Testing: Retained samples for Compound X-102 are pulled at "
            "3, 6, 12, and 24 months for potency and impurity assay testing under ICH Q1A guidelines."
        ),
        metadata={"source": "IB-Compound-X102.pdf", "page": 14},
    ),
]

# ---------------------------------------------------------
# 2. Split & Index into Local ChromaDB
# ---------------------------------------------------------
splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
chunks = splitter.split_documents(docs)

embeddings = OllamaEmbeddings(model="bge-m3")
vectorstore = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    persist_directory="./pharma_chroma_db",
)
retriever = vectorstore.as_retriever(search_kwargs={"k": 2})

# ---------------------------------------------------------
# 3. Build the Grounded Q&A Chain (temperature=0 for accuracy)
# ---------------------------------------------------------
llm = ChatOllama(model="qwen3:8b", temperature=0)

prompt = ChatPromptTemplate.from_template(
    """You are a strict pharmaceutical compliance assistant.
Answer the question using ONLY the context provided below.
Every factual claim MUST include an inline citation in the format [source, p. page].
If the answer is not in the context, reply: "I cannot find this in the approved documents."

Context:
{context}

Question: {question}"""
)


def format_docs(retrieved_docs):
    return "\n\n".join(
        f"[{d.metadata['source']}, p. {d.metadata['page']}]\n{d.page_content}"
        for d in retrieved_docs
    )


rag_chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt
    | llm
)

# ---------------------------------------------------------
# 4. Run Two Test Queries (One Valid, One Out-of-Scope)
# ---------------------------------------------------------
questions = [
    "What is the maximum temperature excursion for Compound X-102, and who must be notified?",
    "What is the recommended dosage of Compound X-102 for pediatric patients?",
]

for q in questions:
    print(f"\nQ: {q}")
    print("-" * 60)
    response = rag_chain.invoke(q)
    print(response.content)