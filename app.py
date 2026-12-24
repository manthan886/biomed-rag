import streamlit as st
from pypdf import PdfReader

from rag import Retriever, answer, chunk, load_scifact


@st.cache_resource(show_spinner="Indexing documents...")
def build_index(uploads):
    if not uploads:
        return Retriever(load_scifact()[0])
    docs = {}
    for name, data in uploads:
        if name.lower().endswith(".pdf"):
            import io
            text = "\n".join(p.extract_text() or "" for p in PdfReader(io.BytesIO(data)).pages)
        else:
            text = data.decode("utf-8", errors="ignore")
        for i, piece in enumerate(chunk(text)):
            docs[f"{name}#{i}"] = piece
    return Retriever(docs) if docs else None


st.title("Biomedical Research Assistant")
st.caption("Searches 5,183 SciFact abstracts, or your own files. Not medical advice.")
files = st.file_uploader("Upload PDF or TXT (optional)", type=["pdf", "txt"],
                         accept_multiple_files=True)
question = st.text_input("Ask a question")
if question:
    retriever = build_index(tuple((f.name, f.getvalue()) for f in files))
    if retriever is None:
        st.error("No text found. Scanned PDFs are not supported.")
        st.stop()
    ids = retriever.hybrid(question, 5)
    try:
        st.write(answer(question, [retriever.docs[i] for i in ids]))
    except Exception as e:
        st.error(f"LLM call failed (check GEMINI_API_KEY): {e}")
    st.subheader("Sources")
    for n, i in enumerate(ids, 1):
        with st.expander(f"[{n}] {i}"):
            st.write(retriever.docs[i])
