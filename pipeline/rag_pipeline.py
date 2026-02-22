"""
LightRAG pipeline — initialisation, ingestion, and query.

LLM:        DeepSeek v3.2 via Novita AI (OpenAI-compatible REST API)
Embeddings: BAAI/bge-small-en-v1.5 running locally via sentence-transformers
             — no additional API key needed, ~90 MB one-time download

LightRAG query modes:
  "naive"  : plain vector search only
  "local"  : knowledge-graph neighbourhood of the most relevant entity
  "global" : community-level graph summaries (cross-country patterns)
  "hybrid" : local + global merged — best for policy synthesis questions
"""

from __future__ import annotations

import asyncio
import functools

import config

# ── Embedding model (loaded once, reused across calls) ────────────────────────
_encoder = None


def _get_encoder():
    """Lazy-load the sentence-transformers model on first call."""
    global _encoder
    if _encoder is None:
        from sentence_transformers import SentenceTransformer
        print(f"Loading embedding model '{config.EMBEDDING_MODEL}' (one-time download if needed)…")
        _encoder = SentenceTransformer(config.EMBEDDING_MODEL)
    return _encoder


async def _local_embed(texts: list[str]) -> list[list[float]]:
    """
    Async wrapper around sentence-transformers encode().

    Runs in a thread-pool executor so it doesn't block the event loop.
    Returns L2-normalised embeddings (required for cosine similarity in LightRAG).
    """
    loop = asyncio.get_event_loop()
    encoder = _get_encoder()
    embeddings = await loop.run_in_executor(
        None,
        functools.partial(encoder.encode, texts, normalize_embeddings=True),
    )
    # LightRAG expects a numpy array (calls .size on the result), not a list
    return embeddings


# ── DeepSeek LLM function ─────────────────────────────────────────────────────

async def _deepseek_complete(
    prompt: str,
    system_prompt: str | None = None,
    history_messages: list[dict] | None = None,
    **kwargs,
) -> str:
    """
    LightRAG-compatible async LLM function using DeepSeek via Novita AI.

    Novita's API is OpenAI-compatible, so we use the openai SDK pointed at
    https://api.novita.ai/openai.

    LightRAG passes keyword_extraction=True during entity/relation extraction;
    this is handled transparently (the model returns JSON naturally).
    """
    from openai import AsyncOpenAI

    # Strip kwargs LightRAG passes that the provider may not accept
    kwargs.pop("keyword_extraction", None)
    kwargs.pop("hashing_kv", None)

    client = AsyncOpenAI(
        api_key=config.NOVITA_API_KEY,
        base_url=config.NOVITA_BASE_URL,
    )

    messages: list[dict] = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    if history_messages:
        messages.extend(history_messages)
    messages.append({"role": "user", "content": prompt})

    response = await client.chat.completions.create(
        model=config.DEEPSEEK_MODEL,
        messages=messages,
    )
    return response.choices[0].message.content


# ── LightRAG initialisation ────────────────────────────────────────────────────

async def initialize_rag():
    """
    Return an initialised LightRAG instance backed by:
      - DeepSeek v3.2 (via Novita AI) for LLM generation
      - BAAI/bge-small-en-v1.5 (local) for embeddings
      - NetworkX for graph storage (in-process, persisted as GraphML)
      - NanoVectorDB for vector storage (file-backed)
      - JsonKVStorage for document/chunk KV stores

    Call once and cache the result — re-initialisation is fast (loads from
    disk) but unnecessary in long-running processes.
    """
    if not config.NOVITA_API_KEY:
        raise RuntimeError(
            "NOVITA_API_KEY is not set. "
            "Add it to your .env file (see .env.example)."
        )

    from lightrag import LightRAG
    from lightrag.utils import EmbeddingFunc

    embedding_func = EmbeddingFunc(
        embedding_dim=config.EMBEDDING_DIM,
        max_token_size=config.EMBEDDING_MAX_TOKENS,
        func=_local_embed,
    )

    rag = LightRAG(
        working_dir=config.LIGHTRAG_WORKING_DIR,
        llm_model_func=_deepseek_complete,
        llm_model_name=config.DEEPSEEK_MODEL,
        embedding_func=embedding_func,
        chunk_token_size=config.CHUNK_TOKEN_SIZE,
        chunk_overlap_token_size=config.CHUNK_OVERLAP_TOKEN_SIZE,
        # Keep LLM concurrency low to respect Novita rate limits
        llm_model_max_async=2,
        embedding_func_max_async=4,
    )

    # LightRAG ≥1.1 requires async storage initialisation
    if hasattr(rag, "initialize_storages"):
        await rag.initialize_storages()

    return rag


# ── Ingestion ──────────────────────────────────────────────────────────────────

async def ingest_document(rag, text: str) -> None:
    """
    Insert a document into LightRAG.

    LightRAG splits the text into chunks, embeds each chunk, and calls the
    LLM to extract entities and relations for the knowledge graph.
    For a 200-page PDF this takes ~5–15 minutes depending on chunk count and
    LLM latency. Progress is printed to stdout by LightRAG's logger.
    """
    await rag.ainsert(text)


# ── Querying ───────────────────────────────────────────────────────────────────

async def query_rag(rag, query: str, mode: str = "hybrid") -> str:
    """
    Query the LightRAG system and return the generated answer string.

    Recommended modes per question type:
      "local"  — specific country or policy details
      "global" — cross-country patterns, rankings
      "hybrid" — synthesis questions (use for all three output types)
      "naive"  — fast sanity-check queries
    """
    from lightrag import QueryParam

    return await rag.aquery(query, param=QueryParam(mode=mode))


# ── Source chunk retrieval ────────────────────────────────────────────────────

async def retrieve_source_chunks(rag, query: str, top_k: int = 10) -> list[dict]:
    """
    Retrieve raw text chunks from LightRAG's vector store without any LLM call.

    This bypasses synthesis entirely — you see the exact document segments
    the system had access to when answering the query.

    Returns list of dicts with keys: rank, score (cosine similarity), text.
    """
    try:
        results = await rag.chunks_vdb.query(query, top_k=top_k)
        chunks = []
        for i, r in enumerate(results):
            content = r.get("content", "").strip()
            if content:
                chunks.append({
                    "rank": i + 1,
                    "score": round(float(r.get("distance", 0.0)), 3),
                    "text": content,
                })
        return chunks
    except Exception as exc:
        return [{"rank": 1, "score": 0.0, "text": f"Could not retrieve chunks: {exc}"}]


# ── Sync wrappers (for Streamlit / CLI) ───────────────────────────────────────

def run_initialize_rag():
    return asyncio.run(initialize_rag())


def run_ingest(rag, text: str) -> None:
    asyncio.run(ingest_document(rag, text))


def run_query(rag, query: str, mode: str = "hybrid") -> str:
    return asyncio.run(query_rag(rag, query, mode=mode))
