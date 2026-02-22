"""
LLM synthesis layer — produces the three output types.

Each output type uses a specific LightRAG query mode tuned to the question:
  - Executive Brief → "hybrid" (needs both local entity facts + global trends)
  - Policy Table    → "global" (requires community-level cross-country data)
  - Trend Analysis  → "hybrid" (synthesis across countries and policies)

The indicator summary from the CSV is injected into the query context so the
LLM can connect empirical spending values with the policy narrative from the
OECD report.
"""

from __future__ import annotations

import asyncio

# ── Prompt templates ───────────────────────────────────────────────────────────

_BRIEF_PROMPT = """\
Using the education spending data and OECD Education Policy Outlook 2025 context below,
write a concise executive brief (3–4 paragraphs) for a senior policymaker. Cover:
1. What the education spending numbers reveal about the current landscape.
2. Key policy findings from the OECD report relevant to these numbers.
3. Notable gaps or concerns between stated goals and actual spending levels.
4. Cite specific report sections or pages where available.

Indicator Data:
{indicator_summary}

Question: What are the key policy insights about government expenditure on education
as a percentage of GDP across OECD countries?"""

_TABLE_PROMPT = """\
Based on the OECD Education Policy Outlook 2025, produce a Markdown table of
country-level education spending policy information. Use exactly these columns:

| Country | Recent Policy Effort | Stated Spending Goal | Target (% GDP) | Timeline |

Include at least 10 OECD countries. Extract information directly from the document.
Use "N/A" where data is not available. Do not add footnotes outside the table.

Question: What are country-specific education spending policies, targets and timelines
reported in the OECD Education Policy Outlook 2025?"""

_TRENDS_PROMPT = """\
Using the education spending data and OECD Education Policy Outlook 2025 context below,
produce a structured trend analysis with three sections:

## Cross-Country Spending Trends
(3–5 bullet points summarising patterns across countries and years)

## Common Policy Levers
(What mechanisms do high-spending countries share? 3–5 bullets)

## Actionable Recommendations for Policymakers
(Concrete, evidence-based recommendations. Number each one.)

Indicator Data:
{indicator_summary}

Question: What trends exist in education expenditure policies across OECD countries,
and what should policymakers prioritise?"""


# ── Output generators ─────────────────────────────────────────────────────────

async def generate_executive_brief(rag, indicator_summary: str) -> str:
    """Output A: Narrative executive brief grounded in graph + vector retrieval."""
    from pipeline.rag_pipeline import query_rag

    query = _BRIEF_PROMPT.format(indicator_summary=indicator_summary)
    return await query_rag(rag, query, mode="hybrid")


async def generate_policy_table(rag) -> str:
    """Output B: Markdown policy table extracted from the knowledge graph."""
    from pipeline.rag_pipeline import query_rag

    return await query_rag(rag, _TABLE_PROMPT, mode="global")


async def generate_trend_analysis(rag, indicator_summary: str) -> str:
    """Output C: Trend synthesis with actionable recommendations."""
    from pipeline.rag_pipeline import query_rag

    query = _TRENDS_PROMPT.format(indicator_summary=indicator_summary)
    return await query_rag(rag, query, mode="hybrid")


async def generate_all_outputs(rag, indicator_summary: str) -> dict[str, str]:
    """
    Run all three generators concurrently and return a dict with keys:
      executive_brief, policy_table, trend_analysis
    """
    brief, table, trends = await asyncio.gather(
        generate_executive_brief(rag, indicator_summary),
        generate_policy_table(rag),
        generate_trend_analysis(rag, indicator_summary),
    )
    return {
        "executive_brief": brief,
        "policy_table": table,
        "trend_analysis": trends,
    }


# ── Sync wrapper ──────────────────────────────────────────────────────────────

def run_generate_all(rag, indicator_summary: str) -> dict[str, str]:
    return asyncio.run(generate_all_outputs(rag, indicator_summary))
