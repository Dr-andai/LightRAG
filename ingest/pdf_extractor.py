"""
PDF extraction using pdfplumber.

Design decisions:
- pdfplumber is used over PyPDF because it natively handles table extraction
  and preserves spatial layout, critical for spending tables in the OECD report.
- Tables are converted to Markdown so LightRAG treats them as structured text
  during entity/relation extraction.
- Each page is prefixed with [Page N] so citations can reference source pages.

Answer to Q1 (tables): pdfplumber.extract_tables() returns row/cell lists.
We convert these to Markdown pipe tables before feeding to LightRAG so the
LLM can parse country-spending-year associations from them.
"""

from __future__ import annotations

from pathlib import Path

import pdfplumber


def extract_text_from_pdf(pdf_path: str | Path) -> str:
    """
    Extract all text and tables from a PDF, page by page.

    Returns a single string suitable for LightRAG ingestion.
    Tables are rendered as Markdown so entity extraction can parse them.
    """
    pdf_path = Path(pdf_path)
    sections: list[str] = []

    with pdfplumber.open(pdf_path) as pdf:
        for page_num, page in enumerate(pdf.pages, start=1):
            page_parts: list[str] = [f"\n\n[Page {page_num}]"]

            # Extract body text (layout=True preserves column order)
            text = page.extract_text(layout=True)
            if text and text.strip():
                page_parts.append(text)

            # Extract tables separately — pdfplumber detects bounding boxes
            tables = page.extract_tables()
            for t_idx, table in enumerate(tables, start=1):
                if table:
                    md = _table_to_markdown(table)
                    if md:
                        page_parts.append(
                            f"\n[Table {t_idx} on Page {page_num}]\n{md}"
                        )

            sections.append("\n".join(page_parts))

    return "\n".join(sections)


def _table_to_markdown(table: list[list[str | None]]) -> str:
    """
    Convert a pdfplumber table (list of rows, each a list of cells) to a
    GitHub-flavored Markdown table.
    """
    if not table or not table[0]:
        return ""

    def clean(cell: str | None) -> str:
        return str(cell or "").replace("\n", " ").strip()

    header = [clean(c) for c in table[0]]
    separator = ["---"] * len(header)
    rows = [[clean(c) for c in row] for row in table[1:] if any(row)]

    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join(separator) + " |",
    ]
    for row in rows:
        # Pad short rows so column counts match
        padded = row + [""] * (len(header) - len(row))
        lines.append("| " + " | ".join(padded[: len(header)]) + " |")

    return "\n".join(lines)
