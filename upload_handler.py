"""处理 Streamlit 上传：解析 PDF / Word / MD / TXT，经清洗后写入 knowledge/texts/uploads/。不含 OCR。"""
import os
import re
from datetime import datetime

from document_cleaning import clean_text
from text_extract import extract_docx_bytes, extract_pdf_bytes


def _safe_stem(name: str, max_len: int = 80) -> str:
    base = os.path.basename(name)
    stem, _ = os.path.splitext(base)
    stem = re.sub(r"[^\w\u4e00-\u9fff._-]", "_", stem).strip("_")
    return (stem or "upload")[:max_len]


def persist_uploaded_document(file_bytes: bytes, original_name: str, dest_dir: str) -> str:
    os.makedirs(dest_dir, exist_ok=True)
    _, ext = os.path.splitext(original_name)
    ext = ext.lower()
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    stem = _safe_stem(original_name)

    if ext == ".pdf":
        text = clean_text(extract_pdf_bytes(file_bytes))
    elif ext in (".md", ".txt", ".markdown"):
        text = clean_text(file_bytes.decode("utf-8", errors="replace"))
    elif ext == ".docx":
        text = clean_text(extract_docx_bytes(file_bytes))
    else:
        raise ValueError("仅支持：.pdf .docx .md .txt .markdown")

    if not text.strip():
        raise ValueError("未能从文件中抽取到可读正文。扫描版 PDF / 加密 / 损坏文件不支持（无 OCR）。")

    # 不再给文件名加时间戳前缀；重名直接覆盖（重复检测已在导入前拦截并经用户确认）
    out_path = os.path.join(dest_dir, f"{stem}.md")
    header = f"<!-- uploaded_from:{original_name} | cleaned_at:{ts} -->\n\n"
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(header)
        f.write(text)
    return out_path
