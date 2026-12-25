"""Web interface — two modes: search (free) and answer (needs an API key).

    streamlit run app.py
"""

import os
import sys
from pathlib import Path

import streamlit as st

# Make src importable so the interface reuses the project logic untouched
sys.path.insert(0, str(Path(__file__).parent / "src"))

from build_index import build_index  # noqa: E402
from config import INDEX_PATH, PDF_DIR  # noqa: E402
from retriever import retrieve  # noqa: E402
from vector_store import load_index  # noqa: E402

st.set_page_config(page_title="AI-PDF", page_icon="📄", layout="centered")


@st.cache_resource(show_spinner="Loading index…")
def cached_index(stamp: float):
    """Streamlit reruns this file on every interaction and the index is heavy.
    The file's modification time is the cache key, so rebuilding invalidates it."""
    return load_index(INDEX_PATH)


st.title("📄 AI-PDF")
st.caption("Ask questions about your PDFs — answers cite the exact page.")

# ────────────────────────────── sidebar ──────────────────────────────
with st.sidebar:
    st.header("Documents")

    uploaded = st.file_uploader("Add PDFs", type="pdf", accept_multiple_files=True)
    if uploaded:
        PDF_DIR.mkdir(parents=True, exist_ok=True)
        for file in uploaded:
            (PDF_DIR / file.name).write_bytes(file.getbuffer())
        st.success(f"Saved {len(uploaded)} file(s). Rebuild the index to use them.")

    indexed = sorted(p.name for p in PDF_DIR.glob("*.pdf"))
    st.write(f"**{len(indexed)}** file(s) available")
    for name in indexed:
        st.caption(f"• {name}")

    if st.button("Rebuild index", use_container_width=True, disabled=not indexed):
        with st.spinner("Extracting, chunking, embedding…"):
            try:
                stats = build_index()
            except ValueError as error:
                st.error(str(error))
                stats = []
        st.cache_resource.clear()
        for name, pages, empty in stats:
            st.write(f"**{name}** — {pages} pages ({empty} with no text)")
        if stats:
            st.success("Index rebuilt.")

    st.divider()
    top_k = st.slider("Passages to retrieve", 1, 10, 3)

    has_key = bool(os.environ.get("ANTHROPIC_API_KEY"))
    # Off by default on purpose: a page reload resets widgets to their default,
    # and a default of "on" would fire a paid request the user never asked for.
    generate = st.toggle("Generate an answer", value=False, disabled=not has_key)
    st.caption(
        "Costs ~$0.015 per question — off by default." if has_key
        else "No API key found — search still works. Add one in .env to enable answers."
    )

# ─────────────────────────────── main ───────────────────────────────
if not INDEX_PATH.exists():
    st.info("No index yet. Add PDFs in the sidebar, then press **Rebuild index**.")
    st.stop()

chunks, vectors = cached_index(INDEX_PATH.stat().st_mtime)
question = st.text_input("Question", placeholder="What was the total revenue in 2024?")

if not question:
    st.stop()

with st.spinner("Searching…"):
    results = retrieve(question, chunks, vectors, top_k)

if generate:
    from answerer import answer  # imported here so search mode needs no key

    with st.spinner("Generating…"):
        text, citations = answer(question, results)

    st.markdown(text)

    if citations:
        st.subheader("Sources")
        for number, citation in enumerate(citations, start=1):
            st.markdown(f"**[{number}] {citation['file']} — page {citation['page']}**")
            st.info(f"“{citation['quote'].strip()}”")
    else:
        st.warning("The model returned no citation — the answer is unsupported.")
else:
    st.subheader("Matching passages")
    for number, (source, page, text, score) in enumerate(results, start=1):
        with st.expander(f"[{number}] {source} — page {page}  ·  {score:.0%} match", expanded=number == 1):
            st.write(text)
