import re
import hashlib
from typing import List, Dict, Any

from app.config import settings

SECTION_PATTERN = re.compile(
    r"^(?:Section\s+\d+[:.\-\s]*.*|\d+\.\d+\s+[A-Z].*|FAQ\s*\d*[:.\-\s]*.*)$",
    re.MULTILINE,
)


def split_text_with_overlap(text: str, chunk_size: int, overlap: int) -> List[str]:
    """Paragraph- and sentence-aware splitter with sliding character overlap."""
    text = text.strip()
    if len(text) <= chunk_size:
        return [text] if text else []

    chunks: List[str] = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        if end < len(text):
            for sep in ["\n\n", "\n", ". ", " "]:
                boundary = text.rfind(sep, start, end)
                if boundary > start + (chunk_size // 3):
                    end = boundary + len(sep)
                    break

        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)

    return chunks


def chunk_documents(
    page_records: List[Dict[str, Any]],
    chunk_size: int = settings.CHUNK_SIZE,
    overlap: int = settings.CHUNK_OVERLAP,
) -> List[Dict[str, Any]]:
    """
    Create section-aware chunks with deterministic hash IDs to prevent
    duplicate indexing in ChromaDB.
    """
    all_chunks: List[Dict[str, Any]] = []
    current_section_by_doc: Dict[str, str] = {}

    for record in page_records:
        text = record["text"]
        meta = record["metadata"]
        source = meta["source"]

        matches = SECTION_PATTERN.findall(text)
        active_section = current_section_by_doc.get(source, "General Policy")
        if matches:
            active_section = matches[0].strip()[:120]
            current_section_by_doc[source] = active_section

        sub_chunks = split_text_with_overlap(text, chunk_size, overlap)

        for idx, chunk_text in enumerate(sub_chunks):
            enriched_text = f"[{source} | Section: {active_section}]\n{chunk_text}"
            unique_hash = hashlib.md5(
                f"{source}:p{meta['page']}:c{idx}:{chunk_text[:80]}".encode("utf-8")
            ).hexdigest()[:12]

            all_chunks.append(
                {
                    "id": f"{source.replace('.pdf', '')}_p{meta['page']}_{unique_hash}",
                    "text": enriched_text,
                    "raw_text": chunk_text,
                    "metadata": {
                        "source": source,
                        "category": meta["category"],
                        "page": meta["page"],
                        "section": active_section,
                        "effective_date": meta.get("effective_date", "2026-10-01"),
                    },
                }
            )

    return all_chunks
