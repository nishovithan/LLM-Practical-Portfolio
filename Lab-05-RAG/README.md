# Lab 05: Retrieval-Augmented Generation (RAG) with LangChain, ChromaDB, Ollama & Streamlit

## Course & Module
- **Course:** PUSL 3205 — Large Language Models and Generative AI
- **Topic:** Retrieval-Augmented Generation (RAG) with LangChain, ChromaDB, Ollama & Streamlit

## Environment & Models
- **Virtual Environment:** `rag_env` (Python 3.12) with dependencies saved in `requirements.txt` (`langchain`, `langchain-community`, `langchain-ollama`, `langchain-chroma`, `chromadb`, `streamlit`, `pymupdf`, etc.)
- **Embedding Model:** `qwen3-embedding:0.6b` via Ollama
- **LLM:** `llama3.2:3b` via Ollama
- **Vector Database:** Local persistent ChromaDB (`chroma_db/`)

## Implementation Summary
- **Ingestion (`ingest.py`):** Loads PDF documents from `data/` using `PyMuPDFLoader`, splits text into chunks (`RecursiveCharacterTextSplitter`), generates embeddings with `qwen3-embedding:0.6b`, and indexes them into ChromaDB.
- **RAG Pipeline (`rag_pipeline.py`):** Retrieves relevant chunks from ChromaDB and generates grounded responses using `llama3.2:3b`.
- **Streamlit Chat App (`app.py`):** Interactive chat assistant supporting multi-PDF upload, indexing new PDFs on demand, and answering questions from uploaded documents.

## Key Observations & Limitations
- Local RAG with `llama3.2:3b` and `qwen3-embedding:0.6b` answers grounded questions locally without sending documents to external APIs.
- Fixed-size chunking and `top-k` dense retrieval can occasionally miss specific sections (such as full module tables or degree lists across multi-page PDFs), motivating advanced RAG techniques like hybrid search, reranking, or hierarchical chunking.