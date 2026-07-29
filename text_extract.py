"""统一文本抽取：PDF（PyMuPDF 优先，pypdf 补足）、Word .docx（python-docx）。不含 OCR。"""
from __future__ import annotations

from io import BytesIO
from typing import Optional


def extract_pdf_bytes(data: bytes) -> str:
    t1 = (_extract_pdf_pymupdf(data) or "").strip()
    t2 = (_extract_pdf_pypdf(data) or "").strip()
    if len(t1) >= 30:
        return t1
    if len(t2) >= 30:
        return t2
    return "\n\n".join(x for x in (t1, t2) if x).strip()


def _extract_pdf_pymupdf(data: bytes) -> Optional[str]:
    try:
        import fitz  # PyMuPDF
    except ImportError:
        return None
    try:
        doc = fitz.open(stream=data, filetype="pdf")
        parts = [doc[i].get_text() or "" for i in range(len(doc))]
        doc.close()
        return "\n\n".join(parts)
    except Exception:
        return None


def _extract_pdf_pypdf(data: bytes) -> Optional[str]:
    try:
        from pypdf import PdfReader
    except ImportError:
        return None
    try:
        reader = PdfReader(BytesIO(data))
        parts = []
        for page in reader.pages:
            t = page.extract_text()
            if t:
                parts.append(t)
        return "\n\n".join(parts)
    except Exception:
        return None


def extract_docx_bytes(data: bytes) -> str:
    import io
    from docx import Document

    doc = Document(io.BytesIO(data))
    lines = []
    for p in doc.paragraphs:
        if p.text and p.text.strip():
            lines.append(p.text.strip())
    for table in doc.tables:
        for row in table.rows:
            for cell in row.cells:
                c = (cell.text or "").strip()
                if c:
                    lines.append(c)
    return "\n".join(lines)
