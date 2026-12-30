"""Turn uploaded files into clean text."""
import io
import re

from docx import Document
from pypdf import PdfReader

EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
PHONE = re.compile(r"(?<!\w)\+?\d[\d\s().-]{8,}\d(?!\w)")
URL = re.compile(r"(https?://|www\.)\S+|(linkedin|github)\.com/\S+", re.I)
SUPPORTED = ("pdf", "docx", "txt")


def extract_text(filename: str, data: bytes) -> str:
    ext = filename.rsplit(".", 1)[-1].lower()
    if ext == "pdf":
        return "\n".join(page.extract_text() or "" for page in PdfReader(io.BytesIO(data)).pages)
    if ext == "docx":
        doc = Document(io.BytesIO(data))
        lines = [p.text for p in doc.paragraphs]
        lines += [c.text for t in doc.tables for row in t.rows for c in row.cells]
        return "\n".join(lines)
    if ext == "txt":
        return data.decode("utf-8", errors="ignore")
    raise ValueError(f"Unsupported file type: .{ext} (use PDF, DOCX or TXT)")


def redact(text: str) -> str:
    """Remove contact details so they cannot influence the score."""
    for pattern in (EMAIL, URL, PHONE):
        text = pattern.sub(" ", text)
    return text


def split_chunks(text: str, max_words: int = 40) -> list[str]:
    """Short line-based chunks, so long resumes are not truncated by the model."""
    chunks = []
    for line in re.split(r"[\n\r]+|(?<=[.!?])\s+", text):
        words = line.split()
        for i in range(0, len(words), max_words):
            piece = " ".join(words[i:i + max_words]).strip("•-–* ")
            if len(piece.split()) >= 3:
                chunks.append(piece)
    return chunks
