import re
from pathlib import Path
from typing import List, Dict, Any
import fitz  # PyMuPDF
import pdfplumber

from app.config import DATA_DIR, CATEGORY_MAP


def normalize_currency_and_text(text: str) -> str:
    """Fix common PDF extraction issues (broken rupee glyph, whitespace)."""
    if not text:
        return ""
    text = text.replace("\uf0b7", "•").replace("\u25a0", "₹").replace("Rs.", "₹")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def format_table_as_markdown(table: List[List[str]]) -> str:
    """Convert a pdfplumber extracted table into clean Markdown rows."""
    if not table or len(table) < 2:
        return ""
    cleaned_rows = []
    for row in table:
        cells = [
            normalize_currency_and_text(cell).replace("\n", " ") if cell else ""
            for cell in row
        ]
        if any(cells):
            cleaned_rows.append(cells)

    if len(cleaned_rows) < 2:
        return ""

    header = cleaned_rows[0]
    md_lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join(["---"] * len(header)) + " |",
    ]
    for row in cleaned_rows[1:]:
        while len(row) < len(header):
            row.append("")
        md_lines.append("| " + " | ".join(row[: len(header)]) + " |")

    return "\n".join(md_lines)


def load_all_pdfs(data_dir: Path = DATA_DIR) -> List[Dict[str, Any]]:
    """
    Dual-engine PDF loader:
    - Extracts narrative text via PyMuPDF
    - Extracts structured tables via pdfplumber and appends them as Markdown
    """
    records: List[Dict[str, Any]] = []
    pdf_files = sorted(data_dir.glob("sample_*.pdf"))

    if not pdf_files:
        raise FileNotFoundError(
            f"No sample_*.pdf files found in {data_dir}. "
            "Copy sample_1.pdf through sample_6.pdf into backend/data/."
        )

    for pdf_path in pdf_files:
        filename = pdf_path.name
        category = CATEGORY_MAP.get(filename, "general")

        doc_fitz = fitz.open(pdf_path)
        with pdfplumber.open(pdf_path) as doc_plumber:
            for page_idx in range(len(doc_fitz)):
                page_num = page_idx + 1
                raw_text = doc_fitz[page_idx].get_text("text")
                clean_text = normalize_currency_and_text(raw_text)

                tables_md = []
                if page_idx < len(doc_plumber.pages):
                    extracted_tables = doc_plumber.pages[page_idx].extract_tables() or []
                    for tbl in extracted_tables:
                        md = format_table_as_markdown(tbl)
                        if md:
                            tables_md.append(md)

                combined_text = clean_text
                if tables_md:
                    combined_text += "\n\n[EXTRACTED TABLES]\n" + "\n\n".join(tables_md)

                if combined_text.strip():
                    records.append(
                        {
                            "text": combined_text,
                            "metadata": {
                                "source": filename,
                                "category": category,
                                "page": page_num,
                                "effective_date": "2026-10-01",
                            },
                        }
                    )

        doc_fitz.close()

    return records
