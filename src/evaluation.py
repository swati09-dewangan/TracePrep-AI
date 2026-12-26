"""Qualitative interview readiness report."""
from langchain_core.documents import Document
from pydantic import BaseModel

from src.llm_utils import generate, strip_invalid_citations
from src.vector_store import VectorStore


class Report(BaseModel):
    demonstrated_strengths: list[str]
    topics_to_revise: list[str]
    concepts_to_explain: list[str]
    deep_dive_questions: list[str]
    preparation_activities: list[str]
    weekly_plan: list[str]
    documentation_limitations: list[str]


def build_report(store: VectorStore) -> tuple[Report | None, list[Document]]:
    chunks = store.sample()
    if not chunks:
        return None, []
    task = (
        "Write an interview readiness report. Cite sources for strengths and project concepts. "
        "weekly_plan has 7 entries, one per day. Topics to revise are suggestions, not proof of weakness. "
        "Note what the documents do not show. No scores, percentages or hiring predictions."
    )
    report = generate(task, chunks, Report)
    for name, items in report:
        setattr(report, name, [strip_invalid_citations(i, len(chunks)) for i in items])
    return report, chunks