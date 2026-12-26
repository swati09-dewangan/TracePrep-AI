"""Retrieval-Augmented Generation for question answering."""
from langchain_core.documents import Document

from config import DEFAULT_TOP_K
from src.llm_utils import generate, strip_invalid_citations
from src.vector_store import VectorStore

NOT_FOUND = "The uploaded documents do not contain this information."


def answer_question(store: VectorStore, question: str, k: int = DEFAULT_TOP_K) -> tuple[str, list[Document]]:
    """Return the answer and the chunks behind labels S1, S2, ..."""
    chunks = store.search(question, k)
    if not chunks:
        return NOT_FOUND, []
    task = f"Answer the question. If the evidence does not answer it, reply exactly: {NOT_FOUND}\nQuestion: {question}"
    return strip_invalid_citations(generate(task, chunks), len(chunks)), chunks