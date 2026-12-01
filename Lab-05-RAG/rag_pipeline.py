from pathlib import Path
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

BASE_DIR = Path(__file__).resolve().parent
PERSIST_DIR = BASE_DIR / "chroma_db"
COLLECTION_NAME = "university_docs"
EMBED_MODEL = "qwen3-embedding:0.6b"
LLM_MODEL = "llama3.2:3b"

PROMPT_TEMPLATE = ChatPromptTemplate.from_template(
    """You are a helpful University AI Assistant. Answer the user's question strictly using the provided context from uploaded documents.
If the answer is not in the context, say clearly that the provided documents do not contain enough information.

Context:
{context}

Question:
{question}

Answer:"""
)


def format_docs(docs):
    parts = []
    for i, d in enumerate(docs, start=1):
        src = d.metadata.get("source_file", d.metadata.get("source", "document"))
        page = d.metadata.get("page", "")
        page_str = f", page {page + 1}" if isinstance(page, int) else ""
        parts.append(f"[Source {i}: {src}{page_str}]\n{d.page_content}")
    return "\n\n".join(parts)


def build_rag_chain(k: int = 4):
    embeddings = OllamaEmbeddings(model=EMBED_MODEL)
    vectorstore = Chroma(
        persist_directory=str(PERSIST_DIR),
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
    )
    retriever = vectorstore.as_retriever(search_kwargs={"k": k})
    llm = ChatOllama(model=LLM_MODEL, temperature=0.2)

    def answer_question(question: str):
        docs = retriever.invoke(question)
        context_text = format_docs(docs)
        chain = PROMPT_TEMPLATE | llm | StrOutputParser()
        answer = chain.invoke({"context": context_text, "question": question})
        return answer, docs

    return answer_question


def main():
    ask = build_rag_chain(k=4)
    print("University RAG Assistant ready. Type 'exit' to quit.")
    while True:
        q = input("\nAsk a university question (or exit): ").strip()
        if not q:
            continue
        if q.lower() in {"exit", "quit"}:
            break
        answer, _ = ask(q)
        print(f"\nAnswer: {answer}")


if __name__ == "__main__":
    main()
