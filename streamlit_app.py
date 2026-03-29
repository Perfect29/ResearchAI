"""
Research Copilot — chat UI (Streamlit) calling the FastAPI backend.

Terminal 1: uvicorn app.main:app --reload
Terminal 2: streamlit run streamlit_app.py
"""

from __future__ import annotations

import os
import uuid
from typing import Any

import httpx
import streamlit as st

DEFAULT_API = os.environ.get("RESEARCH_COPILOT_API", "http://127.0.0.1:8000")

MODE_OPTIONS = [
    "qa_over_docs",
    "summarize_doc",
    "compare_docs",
    "extract_key_concepts",
    "generate_notes",
]

MODE_LABELS = {
    "qa_over_docs": "Chat / Q&A (citations)",
    "summarize_doc": "Summarize document",
    "compare_docs": "Compare two documents",
    "extract_key_concepts": "Key concepts",
    "generate_notes": "Study notes & actions",
}

CHAT_PLACEHOLDERS = {
    "qa_over_docs": "Ask something about your documents…",
    "summarize_doc": "Optional focus (or send · for a general summary)",
    "compare_docs": "What should we compare? (or send · for a default comparison)",
    "extract_key_concepts": "Send any message to extract concepts from scoped docs",
    "generate_notes": "Send any message to build study notes",
}


def _init_state() -> None:
    if "session_id" not in st.session_state:
        st.session_state.session_id = uuid.uuid4().hex
    if "messages" not in st.session_state:
        st.session_state.messages: list[dict[str, Any]] = []


def _new_chat() -> None:
    st.session_state.session_id = uuid.uuid4().hex
    st.session_state.messages = []
    st.session_state.pop("eval_chunks", None)


def _fetch_docs(client: httpx.Client, base: str) -> tuple[list[dict], str | None]:
    try:
        r = client.get(f"{base}/api/documents", timeout=30.0)
        if r.status_code != 200:
            return [], f"Could not load library ({r.status_code})."
        return r.json(), None
    except httpx.RequestError as e:
        return [], f"API unreachable: {e}"


def _render_message(msg: dict[str, Any]) -> None:
    role = msg["role"]
    with st.chat_message(role):
        st.markdown(msg.get("content") or "")
        if role == "assistant":
            cites = msg.get("citations") or []
            if cites:
                with st.expander("Sources", expanded=False):
                    for c in cites:
                        pg = f", p. {c['page']}" if c.get("page") is not None else ""
                        cid = f", `{c.get('chunk_id')}`" if c.get("chunk_id") else ""
                        st.caption(f"**{c.get('file_name')}**{pg}{cid}")
                        st.markdown(f"_{c.get('excerpt', '')}_")
            chunks = msg.get("chunks") or []
            if chunks:
                with st.expander("Retrieved chunks (debug)", expanded=False):
                    for i, ch in enumerate(chunks):
                        st.caption(
                            f"#{i + 1} · {ch.get('file_name')} · p.{ch.get('page')} · score={ch.get('score')}"
                        )
                        st.text((ch.get("text") or "")[:3500])


def _sidebar(
    base: str,
) -> tuple[str, str, str | None, str | None, str | None, bool]:
    st.sidebar.markdown("### Connection")
    base = st.sidebar.text_input("API base URL", value=base)
    base = (base or DEFAULT_API).rstrip("/")

    if st.sidebar.button("New conversation", use_container_width=True):
        _new_chat()
        st.rerun()

    st.sidebar.caption(f"Session `{st.session_state.session_id[:10]}…`")

    st.sidebar.markdown("### Library")
    with httpx.Client(timeout=120.0) as client:
        docs, err = _fetch_docs(client, base)
        if err:
            st.sidebar.warning(err)
        elif not docs:
            st.sidebar.info("No documents yet. Upload below.")
        else:
            for d in docs:
                st.sidebar.text(
                    f"{d.get('file_name', '?')[:40]}\n  {d.get('chunk_count', 0)} chunks"
                )

        file_ids = [d.get("file_id") for d in docs if d.get("file_id")]
        file_labels = {d.get("file_id"): d.get("file_name") for d in docs}

        st.sidebar.markdown("### Add files")
        up = st.sidebar.file_uploader(
            "PDF, TXT, Markdown",
            type=["pdf", "txt", "md", "markdown"],
            accept_multiple_files=True,
            label_visibility="collapsed",
        )
        if up and st.sidebar.button("Ingest uploads", use_container_width=True):
            for f in up:
                f.seek(0)
                r = client.post(
                    f"{base}/api/documents/upload",
                    files={"file": (f.name, f.read(), f.type or "application/octet-stream")},
                )
                if r.status_code != 200:
                    st.sidebar.error(f"{f.name}: {r.status_code}")
                else:
                    st.sidebar.success(f"{f.name} · {r.json().get('chunks_indexed', 0)} chunks")
            st.rerun()

    st.sidebar.markdown("### Mode")
    mode = st.sidebar.selectbox(
        "Workflow",
        options=MODE_OPTIONS,
        format_func=lambda x: MODE_LABELS[x],
        label_visibility="collapsed",
    )

    selected_file: str | None = None
    compare_a: str | None = None
    compare_b: str | None = None

    if mode != "compare_docs":
        if file_ids:
            choice = st.sidebar.selectbox(
                "Scope",
                options=["All documents"] + file_ids,
                format_func=lambda x: "All documents" if x == "All documents" else str(file_labels.get(x, x)),
            )
            selected_file = None if choice == "All documents" else choice
        else:
            st.sidebar.caption("Upload files to scope retrieval.")
    else:
        if len(file_ids) >= 2:
            compare_a = st.sidebar.selectbox(
                "Document A",
                options=file_ids,
                format_func=lambda x: str(file_labels.get(x, x)),
            )
            rest = [x for x in file_ids if x != compare_a]
            compare_b = st.sidebar.selectbox(
                "Document B",
                options=rest,
                format_func=lambda x: str(file_labels.get(x, x)),
            )
        else:
            st.sidebar.warning("Compare needs 2+ documents.")

    debug = st.sidebar.checkbox("Include retrieval debug in replies", value=False)

    with st.sidebar.expander("Retrieval inspector"):
        rq = st.text_input("Query", placeholder="semantic search only", key="eval_q")
        rk = st.number_input("top_k", 1, 20, 5, key="eval_k")
        ev_scope: str | None = None
        if file_ids:
            ev = st.selectbox(
                "Filter",
                ["(none)"] + file_ids,
                format_func=lambda x: "(none)" if x == "(none)" else str(file_labels.get(x, x)),
                key="eval_scope",
            )
            ev_scope = None if ev == "(none)" else ev
        if st.button("Run retrieval", key="eval_go"):
            with httpx.Client(timeout=60.0) as c2:
                er = c2.post(
                    f"{base}/api/eval/retrieval",
                    json={"question": rq or "test", "top_k": int(rk), "file_id": ev_scope},
                )
            if er.status_code != 200:
                st.error(er.text[:500])
            else:
                chunks = er.json().get("chunks", [])
                st.session_state["eval_chunks"] = chunks
                st.success(f"{len(chunks)} chunks")
        if st.session_state.get("eval_chunks"):
            for i, ch in enumerate(st.session_state["eval_chunks"][:8]):
                st.caption(f"#{i + 1} {ch.get('file_name')} score={ch.get('score')}")
                st.text((ch.get("text") or "")[:800])

    return base, mode, selected_file, compare_a, compare_b, debug


def main() -> None:
    st.set_page_config(page_title="Research Copilot", layout="wide", initial_sidebar_state="expanded")
    _init_state()

    base = DEFAULT_API
    base, mode, file_id, compare_a, compare_b, debug = _sidebar(base)

    st.markdown("## Research Copilot")
    st.caption("Chat with your library — answers are grounded with source citations. Adjust mode and scope in the sidebar.")

    for msg in st.session_state.messages:
        _render_message(msg)

    placeholder = CHAT_PLACEHOLDERS.get(mode, "Message…")
    if prompt := st.chat_input(placeholder):
        q = prompt.strip()
        if q in ("·", "-", "—"):
            q = ""

        if mode == "compare_docs" and (not compare_a or not compare_b):
            st.session_state.messages.append({"role": "user", "content": prompt})
            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": "Compare mode needs two documents in the sidebar. Upload at least two files and pick Document A & B.",
                }
            )
            st.rerun()
        elif mode == "qa_over_docs" and not q:
            st.warning("Type a question for Q&A mode.")
        else:
            payload = {
                "session_id": st.session_state.session_id,
                "question": q,
                "mode": mode,
                "file_id": file_id,
                "compare_file_id_a": compare_a,
                "compare_file_id_b": compare_b,
                "debug_retrieval": debug,
            }
            st.session_state.messages.append({"role": "user", "content": prompt})
            with st.chat_message("user"):
                st.markdown(prompt)
            with st.chat_message("assistant"):
                with st.spinner("Retrieving and answering…"):
                    try:
                        with httpx.Client(timeout=120.0) as client:
                            r = client.post(f"{base}/api/chat", json=payload)
                    except httpx.RequestError as e:
                        r = None
                        answer = f"**Network error:** {e}"
                        cites, chunks = [], []
                    else:
                        if r.status_code != 200:
                            detail = r.json().get("detail", r.text) if r.headers.get("content-type", "").startswith(
                                "application/json"
                            ) else r.text
                            answer = f"**Request failed ({r.status_code}):** {detail}"
                            cites, chunks = [], []
                        else:
                            data = r.json()
                            answer = data.get("answer", "")
                            cites = data.get("citations") or []
                            chunks = data.get("retrieved_chunks") or [] if debug else []
                st.markdown(answer)
                if cites:
                    with st.expander("Sources", expanded=True):
                        for c in cites:
                            pg = f", p. {c['page']}" if c.get("page") is not None else ""
                            cid = f", `{c.get('chunk_id')}`" if c.get("chunk_id") else ""
                            st.caption(f"**{c.get('file_name')}**{pg}{cid}")
                            st.markdown(f"_{c.get('excerpt', '')}_")
                if chunks:
                    with st.expander("Retrieved chunks (debug)", expanded=False):
                        for i, ch in enumerate(chunks):
                            st.caption(
                                f"#{i + 1} · {ch.get('file_name')} · p.{ch.get('page')} · score={ch.get('score')}"
                            )
                            st.text((ch.get("text") or "")[:3500])

            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": answer,
                    "citations": cites,
                    "chunks": chunks,
                }
            )


if __name__ == "__main__":
    main()