import re
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

from langchain_ollama import ChatOllama


@dataclass
class RedactionResult:
    sanitized_text: str
    redacted_counts: Dict[str, int] = field(default_factory=dict)
    token_map: Dict[str, str] = field(default_factory=dict)


# Ordered regex patterns for common pharma/clinical PII & confidential IDs
PII_PATTERNS: List[Tuple[str, str]] = [
    ("EMAIL", r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b"),
    ("PHONE", r"\b(?:\+?\d{1,3}[\s.-]?)?(?:\(\d{2,4}\)|\d{2,4})[\s.-]?\d{3,4}[\s.-]?\d{3,4}\b"),
    ("SUBJECT_ID", r"\b(?:SUBJ|PAT|PT)-\d{3,8}\b"),
    ("DOB", r"\b(?:DOB|Date of Birth)\s*[:\-]?\s*\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b"),
    ("INTERNAL_CODE", r"\b(?:CPD|CMP|MK|BNT)-[A-Z0-9]{2,6}(?:-\d{1,4})?\b"),
    ("PATIENT_NAME", r"(?i)\b(?:patient|subject|dr\.?)\s+([A-Z][a-z]+\s+[A-Z][a-z]+)\b"),
]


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
                # Keep the prefix (e.g., 'Patient ') and redact only the name
                full = match.group(0)
                name = match.group(1)
                counters[lbl] = counters.get(lbl, 0) + 1
                token = f"[{lbl}_{counters[lbl]}]"
                counts[lbl] = counts.get(lbl, 0) + 1
                token_map[token] = name
                return full.replace(name, token)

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
    """Optionally restore original values locally AFTER the LLM responds."""
    restored = text
    for token, original in token_map.items():
        restored = restored.replace(token, original)
    return restored


def run_protected_query(user_prompt: str, model_name: str = "qwen3:8b") -> None:
    print("=== 1. ORIGINAL INPUT ===")
    print(user_prompt)

    result = redact_sensitive_text(user_prompt)

    print("\n=== 2. REDACTED INPUT SENT TO LLM ===")
    print(result.sanitized_text)
    print("\nDetected & Redacted:", result.redacted_counts)

    llm = ChatOllama(model=model_name, temperature=0)
    response = llm.invoke(
        "Summarize the following clinical note concisely in 2 sentences, "
        "preserving all bracketed placeholder tokens exactly as written:\n\n"
        f"{result.sanitized_text}"
    )

    print("\n=== 3. RAW LLM OUTPUT (NO PII EXPOSED) ===")
    print(response.content)

    print("\n=== 4. LOCALLY RESTORED OUTPUT ===")
    print(restore_tokens(response.content, result.token_map))


if __name__ == "__main__":
    sample_note = (
        "Patient John Smith (SUBJ-40921, DOB: 04/12/1984) reported mild nausea "
        "after receiving Compound MK-3475 during Phase II follow-up. "
        "Notify Dr. Elena Rostova at e.rostova@sponsor-pharma.com or +41-44-555-0192."
    )
    run_protected_query(sample_note)