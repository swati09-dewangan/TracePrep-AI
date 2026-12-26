"""Check resume claims against uploaded evidence."""
from typing import Literal

from langchain_core.documents import Document
from pydantic import BaseModel, Field

from config import DEFAULT_TOP_K
from src.llm_utils import generate, strip_invalid_citations, valid_labels
from src.vector_store import VectorStore


class Verdict(BaseModel):
    status: Literal["Supported", "Partially Supported", "Not Supported"]
    contradicted: bool = Field(description="True only if the evidence actively conflicts with the claim")
    reasoning: str
    sources: list[str] = Field(description="Labels such as S1")


def parse_claims(text: str) -> list[str]:
    lines = (line.strip().lstrip("-*• ").strip() for line in text.splitlines())
    return list(dict.fromkeys(line for line in lines if line))


def verify_claim(store: VectorStore, claim: str) -> tuple[Verdict, list[Document]]:
    chunks = store.search(claim, DEFAULT_TOP_K)
    if not chunks:
        return Verdict(status="Not Supported", contradicted=False, reasoning="No documents are stored.", sources=[]), []
    task = (
        "Evaluate this resume claim. Supported: all parts are backed. Partially Supported: only some are. "
        "Not Supported: none are, or the evidence conflicts. Missing evidence does not mean the claim is false. "
        "A resume that merely repeats the claim is weak evidence, so say when that is the only support.\n"
        f"Claim: {claim}"
    )
    verdict = generate(task, chunks, Verdict)
    verdict.sources = valid_labels(verdict.sources, len(chunks))
    verdict.reasoning = strip_invalid_citations(verdict.reasoning, len(chunks))
    if verdict.status != "Not Supported" and not verdict.sources:
        verdict.status = "Not Supported"
        verdict.reasoning += " (Downgraded: no valid supporting source was cited.)"
    return verdict, chunks