## Lab 05: Retrieval-Augmented Generation (RAG) using LangChain, ChromaDB, Ollama & Streamlit

Course & Module
Course: PUSL 3205 – Large Language Models and Generative AI Module: Retrieval-Augmented Generation (RAG) using LangChain, ChromaDB, Ollama & Streamlit

Environment & Models
Virtual Environment: ‘rag_env’, with Python version 3.12. Requirements details are listed in ‘requirements.txt’. Packages include: langchain, langchain-community, langchain-ollama and langchain-chroma, together with chromadb, streamlit, pymupdf etc. Embedding: qwen3-embedding:0.6b (Ollama) LLM: llama3.2:3b (Ollama) Vector Database: Self-hosted ChromaDB within ‘chroma_db/’ directory.

Implementation
Ingestion (ingest.py): Utilises ‘PyMuPDFLoader’ to import data from ‘data/’. Text is then divided into sections using ‘RecursiveCharacterTextSplitter’. Embeddings are created for these sections and stored within ChromaDB using the ‘qwen3-embedding:0.6b’ model.
RAG Pipeline (rag_pipeline.py): Relevant text sections are fetched from ChromaDB and then used to create well-informed outputs using the ‘llama3.2:3b’ model.
Streamlit Chat Application (app.py): Enables users to upload multiple PDFs, index further PDFs and query the contents of the up-loaded PDFs.
Key Insights and Constraints

By using ‘llama3.2:3b’ and ‘qwen3-embedding:0.6b’, RAG can provide well-informed local responses to queries without having to share uploaded documents with external APIs.
Whilst constant-length sectioning and top-k similarity-based searches can be effective, they sometimes fail to identify desired information (such as entire module or degree lists that may span several pages within a PDF). Consequently, more sophisticated RAG methods including hybrid search, re-ranking and nested sectioning can be beneficial.
