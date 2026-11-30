import os
import re

import streamlit as st

from docqa.api_client import ApiError, DocQAClient

API_URL = os.getenv("DOCQA_API_URL", "http://127.0.0.1:8000")

st.set_page_config(page_title="Doc Q&A", page_icon="📄", layout="wide")

#st.cache_resource is used to cache the DocQAClient instance, so it is not recreated on every rerun of the Streamlit app. This improves performance and avoids unnecessary API client initialization.
@st.cache_resource
def get_client() -> DocQAClient:
    return DocQAClient(API_URL)

#md_safe is a utility function that escapes special characters in text to prevent them from being interpreted as Markdown formatting. This is useful for displaying file names and headings literally in the Streamlit app, without triggering Markdown rendering.
def md_safe(text: str) -> str:
    """Show file names and headings literally instead of as markdown."""
    return re.sub(r"([\\`*_{}\[\]()#+\-.!|$<>~])", r"\\\1", text)

#get_client initializes the DocQAClient with the API URL, and session state variables are set up to manage messages, file uploader state, and document scope selection. The app checks the health of the API and retrieves the list of documents, handling any ApiError exceptions that may occur during these operations.
client = get_client()
ss = st.session_state
ss.setdefault("messages", [])
ss.setdefault("uploader_key", 0)  #changing it empties the file picker
ss.setdefault("scope_key", 0)     #changing it resets the "search in" picker

#check the health of the API and retrieve the list of documents. If there is an ApiError, display an error message and stop the app.
try:
    health = client.health()
    docs = client.documents()
except ApiError as e:
    st.error(str(e))
    st.code("python -m uvicorn docqa.api.main:app --host 127.0.0.1 --port 8000")
    st.stop()

# ---- Sidebar: documents -----------------------------------------------------------
with st.sidebar:
    st.header("Documents")

    for kind, text in ss.pop("flash", []):  #results from the previous action
        getattr(st, kind)(text)

    files = st.file_uploader(
        "Add PDFs", type="pdf", accept_multiple_files=True, key=f"uploader-{ss.uploader_key}"
    )
    force = st.checkbox("Re-process files that are already stored")
    if st.button("Add to library", type="primary", disabled=not files):
        flash = []
        with st.spinner("Processing... large PDFs can take a minute or more."):
            for f in files:
                try:
                    r = client.upload(f.name, f.getvalue(), force=force)
                except ApiError as e:
                    flash.append(("error", f"{f.name}: {e}"))
                    continue
                label = md_safe(r["source"])
                if r["status"] == "unchanged":
                    flash.append(("info", f"{label} is already in the library."))
                else:
                    verb = "Added" if r["status"] == "ingested" else "Re-processed"
                    flash.append(("success", f"{verb} {label} ({r['chunks']} chunks)."))
        ss.flash = flash
        ss.uploader_key += 1
        st.rerun()

    st.divider()
    if not docs:
        st.caption("No documents yet.")
    for d in docs:
        name_col, button_col = st.columns([5, 1])
        name_col.markdown(f"{md_safe(d['source'])}  \n{d['chunks']} chunks")
        if button_col.button("✕", key=f"del-{d['doc_id']}", help="Delete this document"):
            try:
                client.delete(d["doc_id"])
                ss.flash = [("success", f"Deleted {md_safe(d['source'])}.")]
            except ApiError as e:
                ss.flash = [("error", str(e))]
            ss.scope_key += 1
            st.rerun()

    names = {d["doc_id"]: d["source"] for d in docs}
    selected = st.multiselect(
        "Search in", options=list(names), format_func=names.get,
        placeholder="All documents", key=f"scope-{ss.scope_key}",
    )
    if st.button("Clear chat", disabled=not ss.messages):
        ss.messages = []
        st.rerun()

    st.caption(f"Embedder: {health['embedder']}  \nGeneration: {health['generation']}")

# ---- Chat ---------------------------------------------------------------------------
st.title("Ask your documents")
if not docs:
    st.info("Add a PDF in the sidebar to get started.")


def show_message(msg: dict, idx: int) -> None:
    if msg["role"] == "user":
        st.markdown(md_safe(msg["content"]))
        return
    st.markdown(msg["content"].replace("$", "\\$"))  #a bare $ would start a math block
    if msg.get("truncated"):
        st.caption("The answer was cut off at the token limit.")
    sources = msg.get("sources", [])
    if sources:
        with st.expander(f"Sources ({len(sources)})"):
            for s in sources:
                title = f"**[{s['n']}] {md_safe(s['source'])}**, page {s['page_number']}"
                if s["heading"]:
                    title += f" · {md_safe(s['heading'])}"
                st.markdown(title)
                st.text_area(
                    "passage", s["text"], height=150, disabled=True,
                    label_visibility="collapsed", key=f"src-{idx}-{s['n']}",
                )


for i, msg in enumerate(ss.messages):
    with st.chat_message(msg["role"]):
        show_message(msg, i)

question = st.chat_input("Ask a question about your documents", disabled=not docs)
if question:
    with st.chat_message("user"):
        st.markdown(md_safe(question))
    with st.chat_message("assistant"):
        with st.spinner("Searching and thinking..."):
            try:
                result = client.ask(question, doc_ids=selected or None)
                reply = {"role": "assistant", "content": result["answer"],
                         "sources": result["cited"], "truncated": result["truncated"]}
            except ApiError as e:
                reply = {"role": "assistant", "content": f"⚠️ {e}"}
    ss.messages += [{"role": "user", "content": question}, reply]
    st.rerun()  #redraw everything from saved state, so there is only one place that draws messages