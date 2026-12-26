"""ChromaDB storage, retrieval and deletion."""
import hashlib
from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from config import CHROMA_DB_PATH, DEFAULT_TOP_K, EMBEDDING_MODEL, MAX_CONTEXT_CHUNKS

BATCH_SIZE = 50


class VectorStoreError(Exception):
    """Embedding or database failure."""


class VectorStore:
    def __init__(self, embeddings: Embeddings, path: Path | None = CHROMA_DB_PATH, namespace: str = "") -> None:
        # One collection per embedding model: vectors from different models cannot be mixed.
        suffix = hashlib.sha256(EMBEDDING_MODEL.encode()).hexdigest()[:8]
        self._db = Chroma(
            collection_name=f"traceprep_{suffix}{namespace}",
            embedding_function=embeddings,
            persist_directory=str(path) if path else None,  # None keeps data in memory
            collection_metadata={"hnsw:space": "cosine"},
        )

    def has_document(self, doc_id: str) -> bool:
        """True only if every chunk of the document is stored."""
        records = self._db.get(where={"doc_id": doc_id}, include=["metadatas"])
        metadatas = records["metadatas"]
        return bool(metadatas) and len(metadatas) == metadatas[0]["total_chunks"]

    def add_document(self, chunks: list[Document]) -> bool:
        """Embed and store chunks. Returns False if already stored (no API call)."""
        if not chunks:
            raise VectorStoreError("There are no chunks to store.")
        doc_id = chunks[0].metadata["doc_id"]
        if self.has_document(doc_id):
            return False
        ids = [f"{doc_id}:{c.metadata['chunk_index']}" for c in chunks]
        try:
            for start in range(0, len(chunks), BATCH_SIZE):
                end = start + BATCH_SIZE
                self._db.add_documents(chunks[start:end], ids=ids[start:end])
        except Exception as exc:
            self.delete_document(doc_id)  # never leave a half-stored document
            raise VectorStoreError(f"Embedding failed ({type(exc).__name__}). Check your key, quota and network.") from exc
        return True

    def search(self, query: str, k: int = DEFAULT_TOP_K) -> list[Document]:
        total = self.count()
        if not total:
            return []
        try:
            return self._db.similarity_search(query, k=min(k, total))
        except Exception as exc:
            raise VectorStoreError(f"Search failed ({type(exc).__name__}). Check your key, quota and network.") from exc

    def sample(self, limit: int = MAX_CONTEXT_CHUNKS) -> list[Document]:
        """Evenly spaced chunks from every document, for whole-knowledge-base tasks."""
        records = self._db.get(include=["documents", "metadatas"])
        groups: dict[str, list[Document]] = {}
        for text, meta in zip(records["documents"], records["metadatas"]):
            groups.setdefault(meta["doc_id"], []).append(Document(page_content=text, metadata=meta))
        if not groups:
            return []
        per_doc = max(1, limit // len(groups))
        picked: list[Document] = []
        for chunks in groups.values():
            chunks.sort(key=lambda c: c.metadata["chunk_index"])
            step = max(1.0, len(chunks) / per_doc)
            picked += [chunks[int(i * step)] for i in range(min(per_doc, len(chunks)))]
        return picked[:limit]

    def list_documents(self) -> list[dict]:
        found: dict[str, dict] = {}
        for meta in self._db.get(include=["metadatas"])["metadatas"]:
            doc = found.setdefault(meta["doc_id"], {"doc_id": meta["doc_id"], "source": meta["source"], "chunks": 0, "pages": set()})
            doc["chunks"] += 1
            doc["pages"].add(meta["page"])
        return [{**d, "pages": len(d["pages"])} for d in found.values()]

    def delete_document(self, doc_id: str) -> None:
        ids = self._db.get(where={"doc_id": doc_id}, include=[])["ids"]
        if ids:
            self._db.delete(ids=ids)

    def count(self) -> int:
        return len(self._db.get(include=[])["ids"])