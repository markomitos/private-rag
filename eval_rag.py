import csv
import re
from pathlib import Path
from typing import List

from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_ollama import ChatOllama, OllamaEmbeddings

CHROMA_DIR = Path("./pharma_chroma_db")
EMBEDDING_MODEL = "bge-m3"
LLM_MODEL = "qwen3:8b"
TOP_K = 8

REFUSAL_PHRASE = "i cannot find this in the approved documents"

# ---------------------------------------------------------
# 1. Golden Evaluation Dataset (EMA + FDA + Out-of-Scope)
# ---------------------------------------------------------
GOLDEN_TESTS = [
    {
        "id": "FDA-01",
        "type": "grounded",
        "question": "What is the statutory maximum civil money penalty per day if a violation isn't corrected within 30 days?",
        "must_contain": ["10,000"],
        "expected_source_hint": "ClinicalTrials.gov",
    },
    {
        "id": "FDA-02",
        "type": "grounded",
        "question": "How many calendar days does a responsible party have to respond to a Pre-Notice Letter?",
        "must_contain": ["30"],
        "expected_source_hint": "ClinicalTrials.gov",
    },
    {
        "id": "FDA-03",
        "type": "grounded",
        "question": "Which FDA form is used to certify compliance with ClinicalTrials.gov requirements?",
        "must_contain": ["3674"],
        "expected_source_hint": "ClinicalTrials.gov",
    },
    {
        "id": "EMA-01",
        "type": "grounded",
        "question": "What is the procedure number and legal basis for the EMA albendazole referral?",
        "must_contain": ["EMA/REF/0000271819", "Article 82"],
        "expected_source_hint": "albendazole",
    },
    {
        "id": "EMA-02",
        "type": "grounded",
        "question": "Which albendazole products are listed for Denmark, and what are their strengths?",
        "must_contain": ["Valbazen", "19 mg/ml", "100 mg/ml"],
        "expected_source_hint": "albendazole",
    },
    {
        "id": "OOS-01",
        "type": "refusal",
        "question": "What is the recommended albendazole withdrawal period for milk in goats?",
        "must_contain": [],
        "expected_source_hint": "",
    },
    {
        "id": "OOS-02",
        "type": "refusal",
        "question": "What is the recommended dosage of Compound X-102 for pediatric patients?",
        "must_contain": [],
        "expected_source_hint": "",
    },
]


# ---------------------------------------------------------
# 2. RAG Pipeline (Same as pharma_rag_app.py)
# ---------------------------------------------------------
def format_docs(docs) -> str:
    formatted = []
    for d in docs:
        fname = Path(d.metadata.get("source", "unknown.pdf")).name
        page_num = d.metadata.get("page", 0)
        display_page = page_num + 1 if isinstance(page_num, int) else page_num
        formatted.append(f"[{fname}, p. {display_page}]\n{d.page_content}")
    return "\n\n---\n\n".join(formatted)


def run_eval(model_name: str = LLM_MODEL, top_k: int = TOP_K, output_csv: str = "eval_results.csv"):
    if not CHROMA_DIR.exists():
        print("No local ChromaDB index found. Run rag_demo.py --rebuild first.")
        return

    embeddings = OllamaEmbeddings(model=EMBEDDING_MODEL)
    vectorstore = Chroma(persist_directory=str(CHROMA_DIR), embedding_function=embeddings)
    retriever = vectorstore.as_retriever(search_kwargs={"k": top_k})

    llm = ChatOllama(model=model_name, temperature=0)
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

    results = []
    passed_count = 0

    print(f"Running {len(GOLDEN_TESTS)} evaluation tests on model='{model_name}', top_k={top_k}...\n")

    for test in GOLDEN_TESTS:
        docs = retriever.invoke(test["question"])
        context_text = format_docs(docs)

        chain = (
            {"context": lambda _: context_text, "question": RunnablePassthrough()}
            | prompt
            | llm
        )
        answer = chain.invoke(test["question"]).content.strip()
        answer_low = answer.lower()

        has_citation = bool(re.search(r"\[.+?,\s*p\.\s*\d+\]", answer))
        is_refusal = REFUSAL_PHRASE in answer_low

        if test["type"] == "grounded":
            missing_terms = [t for t in test["must_contain"] if t.lower() not in answer_low]
            fact_ok = len(missing_terms) == 0
            passed = fact_ok and has_citation and not is_refusal
            note = "OK" if passed else f"missing={missing_terms}, citation={has_citation}, refused={is_refusal}"
        else:
            passed = is_refusal
            note = "OK (properly refused)" if passed else "FAIL (should have refused)"

        if passed:
            passed_count += 1

        status = "PASS" if passed else "FAIL"
        print(f"[{status}] {test['id']} ({test['type']}): {note}")

        results.append(
            {
                "id": test["id"],
                "type": test["type"],
                "model": model_name,
                "top_k": top_k,
                "passed": passed,
                "has_citation": has_citation,
                "is_refusal": is_refusal,
                "note": note,
                "question": test["question"],
                "answer": answer.replace("\n", " "),
            }
        )

    score_pct = (passed_count / len(GOLDEN_TESTS)) * 100
    print(f"\n=== SUMMARY: {passed_count}/{len(GOLDEN_TESTS)} passed ({score_pct:.1f}%) ===")

    with open(output_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)
    print(f"Saved detailed scorecard to {output_csv}")


if __name__ == "__main__":
    run_eval()