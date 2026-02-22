"""
Setup verification script — run before using the main application.

Usage:
    python test_setup.py

Checks:
  1. All required packages are importable
  2. Config is valid (API key is set)
  3. Local embedding model loads and produces correct-shaped vectors
  4. DeepSeek LLM connection works (single test call to Novita AI)
  5. LightRAG ingest + query round-trip works end-to-end
"""

from __future__ import annotations

import asyncio
import sys


def _ok(msg: str) -> None:
    print(f"  \033[32m✓\033[0m {msg}")


def _fail(msg: str) -> None:
    print(f"  \033[31m✗\033[0m {msg}")


# ── 1. Imports ─────────────────────────────────────────────────────────────────
def test_imports() -> bool:
    print("\n[1/5] Checking package imports…")
    packages = {
        "lightrag": "lightrag-hku",
        "pdfplumber": "pdfplumber",
        "openai": "openai",
        "streamlit": "streamlit",
        "pandas": "pandas",
        "sentence_transformers": "sentence-transformers",
        "dotenv": "python-dotenv",
    }
    all_ok = True
    for mod, pkg in packages.items():
        try:
            __import__(mod)
            _ok(pkg)
        except ImportError as exc:
            _fail(f"{pkg} — {exc}")
            all_ok = False
    return all_ok


# ── 2. Config ──────────────────────────────────────────────────────────────────
def test_config() -> bool:
    print("\n[2/5] Checking configuration…")
    try:
        import config
        _ok(f"BASE_DIR  = {config.BASE_DIR}")
        _ok(f"CACHE_DIR = {config.CACHE_DIR}")
        _ok(f"LLM       = {config.DEEPSEEK_MODEL} @ {config.NOVITA_BASE_URL}")
        _ok(f"Embedding = {config.EMBEDDING_MODEL} (local, dim={config.EMBEDDING_DIM})")

        if config.NOVITA_API_KEY:
            _ok("NOVITA_API_KEY is set")
        else:
            _fail("NOVITA_API_KEY is not set — add it to your .env file")
            return False
        return True
    except Exception as exc:
        _fail(f"Config error: {exc}")
        return False


# ── 3. Local embeddings ────────────────────────────────────────────────────────
async def _test_embeddings():
    from pipeline.rag_pipeline import _local_embed
    import config

    vecs = await _local_embed(["Education spending in Finland is 5.5% of GDP."])
    assert len(vecs) == 1, "Expected 1 embedding"
    assert len(vecs[0]) == config.EMBEDDING_DIM, f"Expected dim={config.EMBEDDING_DIM}"
    _ok(f"Embedding shape: (1, {len(vecs[0])}) ✓")


def test_embeddings() -> bool:
    print("\n[3/5] Testing local embeddings (BAAI/bge-small-en-v1.5)…")
    print("      (First run downloads ~90 MB from HuggingFace)")
    try:
        asyncio.run(_test_embeddings())
        return True
    except Exception as exc:
        _fail(f"Embedding test failed: {exc}")
        return False


# ── 4. DeepSeek LLM connection ────────────────────────────────────────────────
async def _test_llm():
    from pipeline.rag_pipeline import _deepseek_complete

    reply = await _deepseek_complete(
        "Reply with exactly one sentence about OECD education policy.",
        system_prompt="You are a concise education policy analyst.",
    )
    assert reply and len(reply) > 5, f"Unexpected reply: {reply!r}"
    _ok(f"DeepSeek reply: {reply[:120]}…" if len(reply) > 120 else f"DeepSeek reply: {reply}")


def test_llm() -> bool:
    print("\n[4/5] Testing DeepSeek LLM via Novita AI…")
    try:
        asyncio.run(_test_llm())
        return True
    except Exception as exc:
        _fail(f"LLM test failed: {exc}")
        _fail("Check NOVITA_API_KEY and network connectivity.")
        return False


# ── 5. LightRAG round-trip ────────────────────────────────────────────────────
async def _test_round_trip():
    from pipeline.rag_pipeline import initialize_rag, ingest_document, query_rag

    print("      Initialising LightRAG…")
    rag = await initialize_rag()
    _ok("LightRAG initialised")

    sample = (
        "Finland allocates approximately 5.5% of GDP to education. "
        "The OECD average sits around 4.9%. "
        "Finland's policy targets maintaining top-quintile investment through 2030, "
        "with a focus on early childhood education reform."
    )
    print("      Ingesting sample document (entity extraction via DeepSeek)…")
    await ingest_document(rag, sample)
    _ok("Document ingested and graph updated")

    print("      Querying…")
    result = await query_rag(rag, "What is Finland's education spending target?", mode="naive")
    assert result and len(result) > 5, f"Empty result: {result!r}"
    _ok(f"Query result: {result[:150]}…" if len(result) > 150 else f"Query result: {result}")


def test_round_trip() -> bool:
    print("\n[5/5] Testing LightRAG ingest + query round-trip…")
    try:
        asyncio.run(_test_round_trip())
        return True
    except Exception as exc:
        _fail(f"Round-trip failed: {exc}")
        return False


# ── Main ───────────────────────────────────────────────────────────────────────
def main() -> None:
    print("=" * 55)
    print("  Policy Deep Dive Tool — Setup Verification")
    print("=" * 55)

    steps = [
        test_imports,
        test_config,
        test_embeddings,
        test_llm,
        test_round_trip,
    ]

    for step in steps:
        if not step():
            print(f"\n\033[31mFailed at: {step.__name__}. Fix the issue above and re-run.\033[0m")
            sys.exit(1)

    print("\n\033[32m✓ All checks passed — ready to use!\033[0m")
    print("\nNext steps:")
    print("  1. Place your files in data/:")
    print("       data/oecd_education_policy_outlook_2025.pdf")
    print("       data/education_spending_gdp.csv")
    print("  2. Ingest:  python main.py ingest data/oecd_education_policy_outlook_2025.pdf --csv data/education_spending_gdp.csv")
    print("  3. Query:   python main.py query \"Which countries have the highest education spending targets?\"")
    print("  4. UI:      streamlit run app.py")


if __name__ == "__main__":
    main()
