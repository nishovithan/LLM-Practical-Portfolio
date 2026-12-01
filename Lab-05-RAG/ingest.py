import os
from pathlib import Path
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
PERSIST_DIR = BASE_DIR / "chroma_db"
COLLECTION_NAME = "university_docs"
EMBED_MODEL = "qwen3-embedding:0.6b"


def load_pdfs(data_dir: Path):
    docs = []
    pdf_files = sorted(data_dir.glob("*.pdf"))
    for pdf_path in pdf_files:
        loader = PyMuPDFLoader(str(pdf_path))
        loaded = loader.load()
        for d in loaded:
            d.metadata["source_file"] = pdf_path.name
        docs.extend(loaded)
    return docs


def main():
    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(PERSIST_DIR, exist_ok=True)

    raw_docs = load_pdfs(DATA_DIR)
    if not raw_docs:
        print(f"No PDF files found in '{DATA_DIR}'. Add PDFs and re-run ingest.py.")
        return

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=150,
    )
    chunks = splitter.split_documents(raw_docs)

    embeddings = OllamaEmbeddings(model=EMBED_MODEL)
    Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=str(PERSIST_DIR),
        collection_name=COLLECTION_NAME,
    )
    print(f"Loaded {len(raw_docs)} PDF page(s) from {len(list(DATA_DIR.glob('*.pdf')))} file(s).")
    print(f"Indexed {len(chunks)} chunks into '{PERSIST_DIR}' using '{EMBED_MODEL}'.")


if __name__ == "__main__":
    main()
