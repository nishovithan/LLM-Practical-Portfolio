import tempfile
from pathlib import Path
import streamlit as st
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
PERSIST_DIR = BASE_DIR / "chroma_db"
COLLECTION_NAME = "university_docs"
EMBED_MODEL = "qwen3-embedding:0.6b"
LLM_MODEL = "llama3.2:3b"

st.set_page_config(page_title="University AI Assistant", page_icon="🎓", layout="wide")
st.title("🎓 University AI Assistant")
st.caption("Ask questions based on university documents — upload one or more PDFs anytime.")

PROMPT = ChatPromptTemplate.from_template(
    """You are a helpful University AI Assistant. Answer using the provided document context.
If the answer is not found in the context, say clearly that it is not mentioned in the provided PDFs.

Context:
{context}

Question:
{question}

Answer:"""
)


def ingest_uploaded_pdfs(uploaded_files):
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    PERSIST_DIR.mkdir(parents=True, exist_ok=True)

    all_docs = []
    with tempfile.TemporaryDirectory() as tmpdir:
        for uf in uploaded_files:
            saved_path = DATA_DIR / uf.name
            saved_path.write_bytes(uf.getvalue())

            tmp_pdf = Path(tmpdir) / uf.name
            tmp_pdf.write_bytes(uf.getvalue())

            loader = PyMuPDFLoader(str(tmp_pdf))
            pages = loader.load()
            for p in pages:
                p.metadata["source_file"] = uf.name
            all_docs.extend(pages)

    splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=150)
    chunks = splitter.split_documents(all_docs)

    embeddings = OllamaEmbeddings(model=EMBED_MODEL)
    vectorstore = Chroma(
        persist_directory=str(PERSIST_DIR),
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
    )
    vectorstore.add_documents(chunks)
    return len(uploaded_files), len(all_docs), len(chunks)


def get_vectorstore():
    PERSIST_DIR.mkdir(parents=True, exist_ok=True)
    embeddings = OllamaEmbeddings(model=EMBED_MODEL)
    return Chroma(
        persist_directory=str(PERSIST_DIR),
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
    )


with st.sidebar:
    st.header("Upload PDFs")
    uploaded_files = st.file_uploader(
        "Choose one or more PDF files",
        type=["pdf"],
        accept_multiple_files=True,
    )
    if st.button("Process & Index PDFs", type="primary", disabled=not uploaded_files):
        with st.spinner("Reading, chunking, and indexing PDFs..."):
            n_files, n_pages, n_chunks = ingest_uploaded_pdfs(uploaded_files)
        st.success(f"Indexed {n_chunks} chunks from {n_files} PDF(s) ({n_pages} pages).")

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

user_q = st.chat_input("Ask your university question...")
if user_q:
    st.session_state.messages.append({"role": "user", "content": user_q})
    with st.chat_message("user"):
        st.markdown(user_q)

    with st.chat_message("assistant"):
        with st.spinner("Searching documents and generating answer..."):
            vs = get_vectorstore()
            docs = vs.as_retriever(search_kwargs={"k": 4}).invoke(user_q)
            if not docs:
                reply = "No documents are indexed yet. Please upload one or more PDFs in the sidebar first."
            else:
                context_str = "\n\n".join(
                    f"[{d.metadata.get('source_file', 'PDF')}, p.{d.metadata.get('page', 0) + 1}]\n{d.page_content}"
                    for d in docs
                )
                llm = ChatOllama(model=LLM_MODEL, temperature=0.2)
                chain = PROMPT | llm | StrOutputParser()
                reply = chain.invoke({"context": context_str, "question": user_q})
        st.markdown(reply)
    st.session_state.messages.append({"role": "assistant", "content": reply})
