"""
Streamlit UI — Policy-Aware Indicator Deep Dive Tool.

Run with:
    streamlit run app.py

Long-running operations (ingest, generate) run in daemon threads so the
WebSocket connection stays alive. Streamlit polls via st.rerun() every 3s.
"""

from __future__ import annotations

import asyncio
import os
import sys
import threading
import time
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).parent))
import config

st.set_page_config(
    page_title="Policy-Aware Indicator Deep Dive",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ── Background workers ────────────────────────────────────────────────────────

def _ingest_worker(pdf_path: Path, csv_path: Path | None, state: dict) -> None:
    """
    Runs in a daemon thread so the Streamlit WebSocket stays alive.
    Writes progress keys into state, then sets state["status"] = "done"/"error".
    """
    try:
        from ingest.pdf_extractor import extract_text_from_pdf
        from ingest.csv_loader import load_education_spending_csv, summarize_for_rag
        from pipeline.rag_pipeline import initialize_rag, ingest_document

        async def _run():
            rag = await initialize_rag()

            state["step"] = "Extracting PDF text..."
            pdf_text = extract_text_from_pdf(pdf_path)
            state["chars"] = len(pdf_text)

            combined = pdf_text
            indicator_summary = ""
            if csv_path and csv_path.exists():
                state["step"] = "Loading CSV data..."
                df = load_education_spending_csv(csv_path)
                indicator_summary = summarize_for_rag(df)
                combined = indicator_summary + "\n\n---\n\n" + pdf_text
                state["csv_rows"] = len(df)

            state["indicator_summary"] = indicator_summary
            state["step"] = "Building knowledge graph (entity extraction via DeepSeek)..."
            await ingest_document(rag, combined)

        asyncio.run(_run())
        state["status"] = "done"
    except Exception as exc:
        import traceback
        state["status"] = "error"
        state["error"] = str(exc)
        state["traceback"] = traceback.format_exc()


def _generate_worker(indicator_summary: str, state: dict) -> None:
    """
    Runs in a daemon thread.
    Generates the three LLM outputs AND retrieves raw source chunks for
    the verification panel — both stored in state when done.
    """
    try:
        from pipeline.rag_pipeline import initialize_rag, retrieve_source_chunks
        from synthesis.outputs import generate_all_outputs

        async def _run():
            rag = await initialize_rag()
            outputs = await generate_all_outputs(rag, indicator_summary)
            state["outputs"] = outputs

            # Retrieve raw chunks for verification — no LLM involved
            state["source_chunks"] = await retrieve_source_chunks(
                rag,
                "government expenditure education percentage GDP OECD policy",
                top_k=10,
            )

        asyncio.run(_run())
        state["status"] = "done"
    except Exception as exc:
        state["status"] = "error"
        state["error"] = str(exc)


# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("Configuration")

    api_key_input = st.text_input(
        "Novita API Key",
        value=config.NOVITA_API_KEY,
        type="password",
        help="Set NOVITA_API_KEY in .env or paste here.",
    )
    if api_key_input:
        os.environ["NOVITA_API_KEY"] = api_key_input
        config.NOVITA_API_KEY = api_key_input

    st.divider()
    st.subheader("Documents")

    pdf_file = st.file_uploader(
        "Upload OECD PDF",
        type=["pdf"],
        help="oecd_education_policy_outlook_2025.pdf",
    )
    csv_file = st.file_uploader(
        "Upload Indicator CSV",
        type=["csv"],
        help="education_spending_gdp.csv",
    )

    use_data_dir = st.checkbox(
        "Use files from data/ folder",
        value=not (pdf_file or csv_file),
    )

    st.divider()
    ingest_btn = st.button("Ingest Documents", use_container_width=True)


# ── Header ─────────────────────────────────────────────────────────────────────
st.title("Policy-Aware Indicator Deep Dive")
st.caption("Brain Capital Enablers + AI")


# ── Ingestion state machine ────────────────────────────────────────────────────
ingest_status = st.session_state.get("ingest_status", "idle")

if ingest_btn and ingest_status != "running":
    if not config.NOVITA_API_KEY:
        st.error("Set your Novita API key in the sidebar or in your .env file.")
        st.stop()

    pdf_path: Path | None = None
    if pdf_file:
        tmp = config.DATA_DIR / pdf_file.name
        tmp.write_bytes(pdf_file.read())
        pdf_path = tmp
    elif use_data_dir:
        candidates = list(config.DATA_DIR.glob("*.pdf"))
        if candidates:
            pdf_path = candidates[0]

    csv_path: Path | None = None
    if csv_file:
        tmp = config.DATA_DIR / csv_file.name
        tmp.write_bytes(csv_file.read())
        csv_path = tmp
    elif use_data_dir:
        candidates = list(config.DATA_DIR.glob("*.csv"))
        if candidates:
            csv_path = candidates[0]

    if not pdf_path:
        st.error("No PDF found. Upload a file or place it in the data/ folder.")
        st.stop()

    shared: dict = {}
    st.session_state["ingest_state"] = shared
    st.session_state["ingest_status"] = "running"
    st.session_state["ingest_csv_path"] = csv_path

    threading.Thread(
        target=_ingest_worker,
        args=(pdf_path, csv_path, shared),
        daemon=True,
    ).start()
    st.rerun()

if ingest_status == "running":
    shared = st.session_state.get("ingest_state", {})
    worker_status = shared.get("status")

    if worker_status == "done":
        st.session_state["ingest_status"] = "idle"
        st.session_state["ingested"] = True
        st.session_state["indicator_summary"] = shared.get("indicator_summary", "")
        csv_path = st.session_state.get("ingest_csv_path")
        if csv_path and Path(str(csv_path)).exists():
            from ingest.csv_loader import load_education_spending_csv
            st.session_state["df"] = load_education_spending_csv(csv_path)
        st.rerun()

    elif worker_status == "error":
        st.session_state["ingest_status"] = "idle"
        st.error(f"Ingestion failed: {shared.get('error', 'Unknown error')}")

    else:
        step = shared.get("step", "Starting up...")
        chars = shared.get("chars")
        detail = f"{step} ({chars:,} characters extracted)" if chars else step
        st.info(f"**In progress:** {detail}")
        st.caption(
            "Knowledge graph construction makes one LLM call per chunk. "
            "A full OECD report typically takes 5–15 minutes."
        )
        time.sleep(3)
        st.rerun()

    st.stop()


# ── Indicator panel ────────────────────────────────────────────────────────────
if not st.session_state.get("ingested"):
    st.info(
        "Upload your PDF and CSV in the sidebar, then click **Ingest Documents** "
        "to build the knowledge graph. Analysis will be available after ingestion."
    )
    st.stop()

st.divider()
st.subheader("Indicator")

if "df" in st.session_state:
    from ingest.csv_loader import get_latest_values
    latest = get_latest_values(st.session_state["df"])
    if not latest.empty:
        col1, col2 = st.columns([2, 1])
        with col1:
            st.dataframe(
                latest.sort_values("value", ascending=False).reset_index(drop=True),
                use_container_width=True,
                height=220,
            )
        with col2:
            st.metric(
                "OECD Average (latest)",
                f"{latest['value'].mean():.2f}%",
                help="Mean government expenditure on education as % of GDP",
            )


# ── Generate state machine ─────────────────────────────────────────────────────
st.divider()
st.subheader("Generate Analysis")

gen_status = st.session_state.get("gen_status", "idle")
generate_btn = st.button("Generate All Outputs", type="primary")

if generate_btn and gen_status != "running":
    shared_gen: dict = {}
    st.session_state["gen_state"] = shared_gen
    st.session_state["gen_status"] = "running"

    threading.Thread(
        target=_generate_worker,
        args=(st.session_state.get("indicator_summary", ""), shared_gen),
        daemon=True,
    ).start()
    st.rerun()

if gen_status == "running":
    shared_gen = st.session_state.get("gen_state", {})
    worker_status = shared_gen.get("status")

    if worker_status == "done":
        st.session_state["gen_status"] = "idle"
        st.session_state["outputs"] = shared_gen["outputs"]
        st.session_state["source_chunks"] = shared_gen.get("source_chunks", [])
        st.rerun()
    elif worker_status == "error":
        st.session_state["gen_status"] = "idle"
        st.error(f"Generation failed: {shared_gen.get('error', 'Unknown error')}")
    else:
        st.info("Running hybrid graph + vector queries... (30–90 seconds)")
        time.sleep(3)
        st.rerun()


# ── Output tabs ────────────────────────────────────────────────────────────────
if "outputs" in st.session_state:
    outputs = st.session_state["outputs"]
    tab_brief, tab_table, tab_trends = st.tabs(
        ["Executive Brief", "Policy Table", "Trend Analysis"]
    )

    with tab_brief:
        st.markdown("### Executive Brief")
        st.caption("Narrative synthesis: what the spending numbers mean in policy context.")
        st.markdown(outputs["executive_brief"])

    with tab_table:
        st.markdown("### Comparative Policy Table")
        st.caption("Country-level policies, targets and timelines from the OECD report.")
        st.markdown(outputs["policy_table"])

    with tab_trends:
        st.markdown("### Trend Analysis & Recommendations")
        st.caption("Cross-country patterns and actionable insights for policymakers.")

        if "df" in st.session_state:
            from ingest.csv_loader import extract_country_data, get_time_series

            # Collect countries mentioned across all outputs
            all_text = " ".join(outputs.values())
            matched = extract_country_data(all_text, st.session_state["df"])
            country_names = matched["country"].tolist() if not matched.empty else []

            ts = get_time_series(country_names, st.session_state["df"])
            if not ts.empty:
                label = (
                    f"Education Expenditure — {len(ts.columns)} countries"
                    if country_names
                    else "Education Expenditure — top 10 countries by spend"
                )
                st.markdown(f"**{label}** (% of GDP over time)")
                st.line_chart(ts, use_container_width=True)
                st.caption(
                    "Source: your CSV file. Countries shown were referenced in "
                    "the generated outputs." if country_names else
                    "Source: your CSV file. No country names matched — showing top 10 by average spend."
                )
            st.divider()

        st.markdown(outputs["trend_analysis"])

    with st.expander("Raw outputs (debug)"):
        st.json(outputs)

# ── Sources & Verification panel ──────────────────────────────────────────────
if "outputs" in st.session_state:
    st.divider()
    st.subheader("Sources & Verification")
    st.caption(
        "Cross-check the generated outputs against your actual data and the "
        "raw document segments the system retrieved."
    )

    vtab_countries, vtab_chunks = st.tabs(["Countries Referenced", "Source Document Chunks"])

    with vtab_countries:
        st.markdown(
            "Countries mentioned in the generated outputs, matched against "
            "your CSV file. Use this to spot-check quoted figures."
        )
        if "df" in st.session_state:
            from ingest.csv_loader import extract_country_data, _detect_country_column
            df = st.session_state["df"]
            all_output_text = " ".join(st.session_state["outputs"].values())
            matched = extract_country_data(all_output_text, df)
            if matched.empty:
                st.warning(
                    "No countries matched. The LLM may have used names that differ "
                    "from your CSV. See the expander below for the names in your file."
                )
                with st.expander("Country names in your CSV"):
                    country_col = _detect_country_column(df)
                    st.write(sorted(df[country_col].dropna().unique().tolist()))
            else:
                st.dataframe(matched, use_container_width=True)
                st.caption(
                    f"{len(matched)} countries from your CSV were referenced in the outputs."
                )
        else:
            st.info("No CSV loaded — upload a CSV to enable this check.")

    with vtab_chunks:
        st.markdown(
            "Raw text segments retrieved directly from the ingested document "
            "by vector search — **no LLM involved**. These are the passages "
            "the model had access to when generating the outputs."
        )
        chunks = st.session_state.get("source_chunks", [])
        if not chunks:
            st.info("Source chunks not available. Re-run generation to populate this panel.")
        else:
            for chunk in chunks:
                with st.expander(
                    f"Chunk {chunk['rank']} — relevance score: {chunk['score']}"
                ):
                    st.text(chunk["text"])
