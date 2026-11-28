import json
import os
import requests
import streamlit as st

API_URL = os.getenv("RAG_API_URL", "http://127.0.0.1:8000")
RAG_API_KEY = os.getenv("RAG_API_KEY", "").strip()


def _auth_headers() -> dict[str, str]:
    return {"X-API-Key": RAG_API_KEY} if RAG_API_KEY else {}


st.set_page_config(page_title="Document Q&A", layout="wide")
st.title("Document Q&A")
st.caption("Upload PDF documents, choose which files to search, and ask questions with page-level citations.")


def check_backend_health() -> bool:
    try:
        resp = requests.get(f"{API_URL}/health", timeout=3)
        return resp.status_code == 200
    except Exception:
        return False


def fetch_models() -> tuple[list[str], str]:
    try:
        resp = requests.get(f"{API_URL}/models", headers=_auth_headers(), timeout=5)
        if resp.status_code == 200:
            data = resp.json()
            return data.get("models", []), data.get("default", "qwen2.5:3b")
    except Exception:
        pass
    return [], "qwen2.5:3b"


def fetch_documents() -> list[dict]:
    try:
        resp = requests.get(f"{API_URL}/documents", headers=_auth_headers(), timeout=5)
        if resp.status_code == 200:
            return resp.json().get("documents", [])
    except Exception:
        pass
    return []


def format_chat_markdown(history: list[dict]) -> str:
    lines = ["# Document Q&A Transcript\n"]
    for msg in history:
        role = "User" if msg["role"] == "user" else "Assistant"
        lines.append(f"## {role}\n\n{msg['content']}\n")
        if msg["role"] == "assistant" and msg.get("sources"):
            lines.append("**Sources:**")
            for idx, src in enumerate(msg["sources"], start=1):
                if isinstance(src, dict):
                    name = src.get("source", "unknown")
                    page = src.get("page")
                    loc = f"{name}, Page {page}" if page is not None else name
                    lines.append(f"- [{idx}] {loc}")
            lines.append("")
    return "\n".join(lines)


def render_sources(sources: list[dict]) -> None:
    if not sources:
        return

    citation_tags = []
    seen = set()
    for src in sources:
        if isinstance(src, dict):
            name = src.get("source", "unknown")
            page = src.get("page")
            tag = f"{name} (p. {page})" if page is not None else name
            if tag not in seen:
                seen.add(tag)
                citation_tags.append(tag)
    if citation_tags:
        st.caption("Citations: " + " | ".join(citation_tags))

    with st.expander(f"View Source Chunks ({len(sources)})"):
        for idx, src in enumerate(sources, start=1):
            if isinstance(src, dict):
                name = src.get("source", "unknown")
                page = src.get("page")
                score = src.get("score")
                rerank_score = src.get("rerank_score")

                header = f"**{idx}. {name}**"
                if page is not None:
                    header += f" — Page {page}"
                st.markdown(header)

                metrics = []
                if score is not None:
                    metrics.append(f"Similarity: {score}")
                if rerank_score is not None:
                    metrics.append(f"Rerank: {rerank_score}")
                if metrics:
                    st.caption(" | ".join(metrics))

                st.text(src.get("text", ""))
            else:
                st.write(src)


def ask_and_stream(
    question_text: str,
    selected_model: str,
    sources_payload: list[str] | None,
    top_k: int,
    show_rewritten: bool,
) -> None:
    st.session_state.chat_history.append({"role": "user", "content": question_text})
    with st.chat_message("user"):
        st.markdown(question_text)

    history_payload = [
        {"role": m["role"], "content": m["content"]}
        for m in st.session_state.chat_history[:-1]
    ]

    with st.chat_message("assistant"):
        rewritten_placeholder = st.empty()
        response_placeholder = st.empty()
        full_answer = ""
        retrieved_sources = []
        rewritten_query = None

        try:
            with requests.post(
                f"{API_URL}/ask/stream",
                headers=_auth_headers(),
                json={
                    "question": question_text,
                    "model": selected_model,
                    "sources": sources_payload,
                    "history": history_payload,
                    "top_k": top_k,
                },
                stream=True,
                timeout=180,
            ) as resp:
                if resp.status_code != 200:
                    try:
                        detail = resp.json().get("detail", resp.text)
                    except Exception:
                        detail = resp.text
                    full_answer = f"Request rejected ({resp.status_code}): {detail}"
                    response_placeholder.error(full_answer)
                else:
                    for raw_line in resp.iter_lines(decode_unicode=True):
                        if not raw_line:
                            continue
                        event = json.loads(raw_line)
                        etype = event.get("type")
                        if etype == "sources":
                            retrieved_sources = event.get("sources", [])
                            rewritten_query = event.get("rewritten_query")
                            if show_rewritten and rewritten_query and rewritten_query != question_text:
                                rewritten_placeholder.caption(f"Searched: {rewritten_query}")
                        elif etype == "token":
                            full_answer += event.get("content", "")
                            response_placeholder.markdown(full_answer)
                        elif etype == "done":
                            response_placeholder.markdown(full_answer)
        except Exception as exc:
            full_answer = f"Could not reach backend API at {API_URL}: {exc}"
            response_placeholder.error(full_answer)

        render_sources(retrieved_sources)

    st.session_state.chat_history.append(
        {
            "role": "assistant",
            "content": full_answer,
            "sources": retrieved_sources,
            "rewritten_query": rewritten_query,
            "question": question_text,
        }
    )


if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "uploaded_files_done" not in st.session_state:
    st.session_state.uploaded_files_done = set()

# ----------------------
# Sidebar: Setup & Files
# ----------------------
with st.sidebar:
    st.subheader("1. Upload Documents")
    uploaded_files = st.file_uploader(
        "Select PDF, TXT, or Markdown files (max 20 MB each)",
        type=["pdf", "txt", "md"],
        accept_multiple_files=True,
    )
    if uploaded_files:
        pending_files = [
            f for f in uploaded_files
            if f"{f.name}:{f.size}" not in st.session_state.uploaded_files_done
        ]
        if pending_files:
            if st.button(
                f"Upload & Index ({len(pending_files)})",
                type="primary",
                use_container_width=True,
            ):
                progress = st.progress(0)
                for idx, pdf_file in enumerate(pending_files, start=1):
                    try:
                        resp = requests.post(
                            f"{API_URL}/upload",
                            headers=_auth_headers(),
                            files={"file": (pdf_file.name, pdf_file.getvalue(), "application/octet-stream")},
                            timeout=120,
                        )
                        if resp.status_code == 200:
                            info = resp.json()
                            st.session_state.uploaded_files_done.add(f"{pdf_file.name}:{pdf_file.size}")
                            st.success(f"{pdf_file.name}: {info.get('chunks_stored', 0)} chunks indexed.")
                        else:
                            detail = resp.json().get("detail", resp.text)
                            st.error(f"{pdf_file.name}: {detail}")
                    except Exception as exc:
                        st.error(f"{pdf_file.name}: {exc}")
                    progress.progress(idx / len(pending_files))
        else:
            st.info("Selected PDF(s) are already indexed.")

    st.divider()
    st.subheader("2. Indexed Documents")
    docs = fetch_documents()
    selected_sources = []
    if not docs:
        st.caption("No documents indexed yet.")
    else:
        st.caption("Checked documents are included in search.")
        for doc in docs:
            name = doc["source"]
            chunks = doc["chunks"]
            col1, col2 = st.columns([3, 1])
            with col1:
                if st.checkbox(f"{name} ({chunks} chunks)", value=True, key=f"filter_{name}"):
                    selected_sources.append(name)
            with col2:
                if st.button("Remove", key=f"del_{name}", use_container_width=True):
                    requests.delete(f"{API_URL}/documents/{name}", headers=_auth_headers(), timeout=10)
                    st.session_state.uploaded_files_done = {
                        k for k in st.session_state.uploaded_files_done if not k.startswith(f"{name}:")
                    }
                    st.rerun()

    st.divider()
    st.subheader("3. Model & Settings")
    backend_ok = check_backend_health()
    models, default_model = fetch_models()
    st.caption(
        f"Backend: {'Online' if backend_ok else 'Offline'} | "
        f"Ollama: {'Ready' if models else 'No models detected'}"
    )
    if models:
        default_idx = models.index(default_model) if default_model in models else 0
        selected_model = st.selectbox("Model", models, index=default_idx)
    else:
        selected_model = st.text_input("Model", value=default_model)
        st.caption("Start Ollama (`ollama serve`) and pull a model (`ollama pull qwen2.5:3b`).")

    with st.expander("Advanced"):
        top_k = st.slider("Retrieved chunks (top_k)", min_value=1, max_value=10, value=5)
        show_rewritten = st.checkbox("Show rewritten search query", value=True)

    if st.session_state.chat_history:
        st.download_button(
            "Export Chat (.md)",
            data=format_chat_markdown(st.session_state.chat_history),
            file_name="document_qa_chat.md",
            mime="text/markdown",
            use_container_width=True,
        )
        if st.button("Clear Conversation", use_container_width=True):
            st.session_state.chat_history = []
            st.rerun()

# ----------------------
# Main Chat Area
# ----------------------
sources_payload = selected_sources if docs else None

if not st.session_state.chat_history:
    if not docs:
        st.markdown(
            """
            ### How to use
            1. **Upload PDFs** in the sidebar and click **Upload & Index**.
            2. **Select documents** you want to include in your search.
            3. **Ask a question** below to get grounded answers with page citations.
            """
        )
    else:
        st.markdown("#### Ready to answer questions from your indexed documents")
        st.caption("Try one of these starter questions or type your own below:")
        col_a, col_b, col_c = st.columns(3)
        starter_question = None
        if col_a.button("What is the main topic of this document?", use_container_width=True):
            starter_question = "What is the main topic of this document?"
        if col_b.button("Summarize the key findings or takeaways.", use_container_width=True):
            starter_question = "Summarize the key findings or takeaways."
        if col_c.button("List any important dates, numbers, or metrics.", use_container_width=True):
            starter_question = "List any important dates, numbers, or metrics."

        if starter_question:
            ask_and_stream(starter_question, selected_model, sources_payload, top_k, show_rewritten)
            st.rerun()

for msg in st.session_state.chat_history:
    with st.chat_message(msg["role"]):
        if (
            msg["role"] == "assistant"
            and show_rewritten
            and msg.get("rewritten_query")
            and msg.get("rewritten_query") != msg.get("question")
        ):
            st.caption(f"Searched: {msg['rewritten_query']}")
        st.markdown(msg["content"])
        if msg["role"] == "assistant":
            render_sources(msg.get("sources", []))

question = st.chat_input("Ask a question about your documents...")
if question:
    ask_and_stream(question, selected_model, sources_payload, top_k, show_rewritten)
