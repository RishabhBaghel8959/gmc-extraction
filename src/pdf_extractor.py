"""
Layout-aware PDF -> text extraction.

GMC policy PDFs pack the fields we care about into tables at least as
often as prose (room rent grids, SI-tier tables, demographic counts).
A naive `pdftotext` dump collapses table columns into unreadable runs,
so this module extracts text and tables *separately* per page and
recombines them: prose stays prose, and every detected table is
rendered as a clearly-delimited markdown grid inline at the point it
occurred. That keeps row/column relationships intact for the LLM
(e.g. "Rs. 300,000 SI -> 2% per day room rent -> 4% per day ICU" stays
one row instead of three floating numbers).
"""

from __future__ import annotations
from dataclasses import dataclass
import pdfplumber


@dataclass
class ExtractedDocument:
    source_path: str
    num_pages: int
    text: str  # full recombined text, with page + table markers


def _table_to_markdown(table: list[list[str | None]]) -> str:
    rows = [[(cell or "").replace("\n", " ").strip() for cell in row] for row in table]
    if not rows:
        return ""
    lines = []
    header = rows[0]
    lines.append("| " + " | ".join(header) + " |")
    lines.append("| " + " | ".join(["---"] * len(header)) + " |")
    for row in rows[1:]:
        # pad/truncate to header width defensively — some PDFs emit ragged rows
        row = (row + [""] * len(header))[: len(header)]
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def extract_document(path: str) -> ExtractedDocument:
    page_blocks: list[str] = []
    with pdfplumber.open(path) as pdf:
        num_pages = len(pdf.pages)
        for i, page in enumerate(pdf.pages, start=1):
            page_text = page.extract_text() or ""

            tables = []
            try:
                tables = page.extract_tables() or []
            except Exception:
                tables = []

            block = [f"\n=== PAGE {i} ==="]
            if page_text.strip():
                block.append(page_text.strip())
            for t_idx, table in enumerate(tables, start=1):
                md = _table_to_markdown(table)
                if md:
                    block.append(f"\n[TABLE {i}.{t_idx}]\n{md}\n[/TABLE {i}.{t_idx}]")
            page_blocks.append("\n".join(block))

    return ExtractedDocument(
        source_path=path,
        num_pages=num_pages,
        text="\n".join(page_blocks).strip(),
    )


if __name__ == "__main__":
    import sys
    doc = extract_document(sys.argv[1])
    print(f"{doc.num_pages} pages, {len(doc.text)} chars")
    print(doc.text[:2000])
