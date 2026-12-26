"""Extract text and metadata from PDF and TXT files."""
import hashlib
from io import BytesIO
from pathlib import Path

from langchain_core.documents import Document
from pypdf import PdfReader


class DocumentError(Exception):
    """A file that cannot be processed, with a user-friendly reason."""


def make_document_id(filename: str, data: bytes) -> str:
    """Stable ID from the filename and the SHA-256 of the content."""
    content_hash = hashlib.sha256(data).hexdigest()
    return hashlib.sha256(f"{filename}:{content_hash}".encode()).hexdigest()


def _read_pdf(data: bytes) -> list[str]:
    try:
        reader = PdfReader(BytesIO(data))
        if reader.is_encrypted and not reader.decrypt(""):
            raise DocumentError("PDF is password protected.")
        return [page.extract_text() or "" for page in reader.pages]
    except DocumentError:
        raise
    except Exception as exc:  # pypdf raises many types for damaged files
        raise DocumentError("Invalid or corrupted PDF.") from exc


def load_document(filename: str, data: bytes) -> list[Document]:
    """Return one Document per non-empty page (TXT files count as page 1)."""
    name = Path(filename).name
    suffix = Path(name).suffix.lower()
    if suffix not in {".pdf", ".txt"}:
        raise DocumentError("Unsupported file type. Upload PDF or TXT.")
    if not data:
        raise DocumentError("File is empty.")
    if suffix == ".pdf":
        pages = _read_pdf(data)
    else:
        try:
            pages = [data.decode("utf-16" if data[:2] in (b"\xff\xfe", b"\xfe\xff") else "utf-8-sig")]
        except UnicodeDecodeError as exc:
            raise DocumentError("Text file must be UTF-8 or UTF-16 encoded.") from exc

    doc_id = make_document_id(name, data)
    documents = [
        Document(page_content=text.strip(), metadata={"source": name, "page": number, "doc_id": doc_id})
        for number, text in enumerate(pages, start=1)
        if text.strip()
    ]
    if not documents:
        hint = " It may be a scanned PDF; OCR is not supported." if suffix == ".pdf" else ""
        raise DocumentError("No text could be extracted." + hint)
    return documents