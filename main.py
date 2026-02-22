"""
CLI entry point for the Policy-Aware Indicator Deep Dive Tool.

Commands:
  ingest   — extract PDF/CSV and build the LightRAG knowledge graph
  query    — ask an ad-hoc question against the built graph
  generate — produce all three output types (Brief, Table, Trends)

Examples:
  python main.py ingest data/oecd_report.pdf --csv data/education_spending.csv
  python main.py query "Which countries have the highest education spending targets?"
  python main.py query "What are Finland's education policies?" --mode local
  python main.py generate --csv data/education_spending.csv
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

# Ensure the project root is importable when run as `python main.py`
sys.path.insert(0, str(Path(__file__).parent))


# ── Sub-command handlers ───────────────────────────────────────────────────────

async def cmd_ingest(args: argparse.Namespace) -> None:
    from ingest.pdf_extractor import extract_text_from_pdf
    from ingest.csv_loader import load_education_spending_csv, summarize_for_rag
    from pipeline.rag_pipeline import initialize_rag, ingest_document

    pdf_path = Path(args.pdf)
    if not pdf_path.exists():
        print(f"Error: PDF not found at {pdf_path}")
        sys.exit(1)

    print("Initialising LightRAG…")
    rag = await initialize_rag()

    print(f"Extracting text from {pdf_path.name}…")
    pdf_text = extract_text_from_pdf(pdf_path)
    print(f"Extracted {len(pdf_text):,} characters.")

    combined = pdf_text
    if args.csv:
        csv_path = Path(args.csv)
        if not csv_path.exists():
            print(f"Warning: CSV not found at {csv_path}, skipping.")
        else:
            print(f"Loading CSV from {csv_path.name}…")
            df = load_education_spending_csv(csv_path)
            summary = summarize_for_rag(df)
            combined = summary + "\n\n---\n\n" + pdf_text
            print(f"Loaded {len(df)} rows of indicator data.")

    print("Ingesting into LightRAG (entity extraction may take several minutes)…")
    await ingest_document(rag, combined)
    print("Done. Knowledge graph saved to:", rag.working_dir)


async def cmd_query(args: argparse.Namespace) -> None:
    from pipeline.rag_pipeline import initialize_rag, query_rag

    print(f"Initialising LightRAG (mode={args.mode})…")
    rag = await initialize_rag()

    print(f"Query: {args.query!r}\n")
    result = await query_rag(rag, args.query, mode=args.mode)
    print(result)


async def cmd_generate(args: argparse.Namespace) -> None:
    from pipeline.rag_pipeline import initialize_rag
    from synthesis.outputs import generate_all_outputs

    indicator_summary = ""
    if args.csv:
        from ingest.csv_loader import load_education_spending_csv, summarize_for_rag
        csv_path = Path(args.csv)
        if csv_path.exists():
            df = load_education_spending_csv(csv_path)
            indicator_summary = summarize_for_rag(df)
            print(f"Loaded {len(df)} rows of indicator data.")

    print("Initialising LightRAG…")
    rag = await initialize_rag()

    print("Generating outputs (this may take 60–120 seconds)…\n")
    outputs = await generate_all_outputs(rag, indicator_summary)

    separator = "\n" + "=" * 60 + "\n"

    print(separator + "EXECUTIVE BRIEF" + separator)
    print(outputs["executive_brief"])

    print(separator + "COMPARATIVE POLICY TABLE" + separator)
    print(outputs["policy_table"])

    print(separator + "TREND ANALYSIS & RECOMMENDATIONS" + separator)
    print(outputs["trend_analysis"])

    if args.output:
        out_path = Path(args.output)
        out_path.write_text(
            "\n".join([
                "# Policy-Aware Indicator Deep Dive — Generated Outputs\n",
                "## Executive Brief\n",
                outputs["executive_brief"],
                "\n## Comparative Policy Table\n",
                outputs["policy_table"],
                "\n## Trend Analysis & Recommendations\n",
                outputs["trend_analysis"],
            ])
        )
        print(f"\nOutputs saved to {out_path}")


# ── Argument parser ────────────────────────────────────────────────────────────

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="lightrag-policy",
        description="Policy-Aware Indicator Deep Dive Tool — Brain Capital Enablers",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # ingest
    p_ingest = sub.add_parser("ingest", help="Build the knowledge graph from PDF (+ CSV)")
    p_ingest.add_argument("pdf", help="Path to the OECD policy PDF")
    p_ingest.add_argument("--csv", help="Path to education spending CSV (optional)")

    # query
    p_query = sub.add_parser("query", help="Ask an ad-hoc question")
    p_query.add_argument("query", help="Question to ask")
    p_query.add_argument(
        "--mode",
        choices=["naive", "local", "global", "hybrid"],
        default="hybrid",
        help="LightRAG retrieval mode (default: hybrid)",
    )

    # generate
    p_gen = sub.add_parser("generate", help="Generate all three analysis outputs")
    p_gen.add_argument("--csv", help="Path to education spending CSV")
    p_gen.add_argument("--output", "-o", help="Save outputs to a Markdown file")

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    dispatch = {
        "ingest": cmd_ingest,
        "query": cmd_query,
        "generate": cmd_generate,
    }
    asyncio.run(dispatch[args.command](args))


if __name__ == "__main__":
    main()
