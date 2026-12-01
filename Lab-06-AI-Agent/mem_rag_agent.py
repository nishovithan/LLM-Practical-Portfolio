import json
import os
import re
import sqlite3
from datetime import datetime
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_core.tools import tool
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage, ToolMessage

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, "student_memory.db")
CHROMA_DIR = os.path.abspath(os.path.join(BASE_DIR, "..", "Lab-05-RAG", "chroma_db"))

# --- 1. SQLite Long-Term Memory Setup ---
conn = sqlite3.connect(DB_PATH, check_same_thread=False)
cursor = conn.cursor()
cursor.execute(
    """
    CREATE TABLE IF NOT EXISTS memories (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        fact TEXT UNIQUE,
        created_at TEXT
    )
    """
)
conn.commit()


def save_memory_fact(fact: str) -> bool:
    fact = fact.strip()
    if not fact:
        return False
    cursor.execute("SELECT 1 FROM memories WHERE LOWER(fact) = LOWER(?)", (fact,))
    if cursor.fetchone():
        return False
    cursor.execute(
        "INSERT INTO memories (fact, created_at) VALUES (?, ?)",
        (fact, datetime.now().isoformat()),
    )
    conn.commit()
    return True


def get_all_memories() -> list[str]:
    cursor.execute("SELECT fact FROM memories ORDER BY id ASC")
    return [row[0] for row in cursor.fetchall()]


def extract_and_save_memories(llm_plain: ChatOllama, user_text: str) -> list[str]:
    prompt = (
        "Extract any personal facts, preferences, degree/program info, or study goals from the user message. "
        "Return ONLY concise bullet facts (one per line), or NONE if there are no personal facts to store.\n"
        f"User message: {user_text}"
    )
    out = llm_plain.invoke([HumanMessage(content=prompt)]).content.strip()
    saved = []
    if out and out.upper() != "NONE":
        for line in out.splitlines():
            clean = line.lstrip("-*•0123456789. ").strip()
            if clean and clean.upper() != "NONE" and save_memory_fact(clean):
                saved.append(clean)
    return saved


# --- 2. ChromaDB RAG Retriever Setup (from Lab 5) ---
embeddings = OllamaEmbeddings(model="qwen3-embedding:0.6b")
vectorstore = Chroma(persist_directory=CHROMA_DIR, embedding_function=embeddings)
retriever = vectorstore.as_retriever(search_kwargs={"k": 4})


# --- 3. Agent Tools ---
@tool
def calculate_expression(expression: str) -> str:
    """Evaluates a basic mathematical expression such as '25*4' or '(12+8)/4'."""
    allowed = set("0123456789+-*/(). ")
    if not set(expression).issubset(allowed):
        return "Invalid characters in mathematical expression."
    try:
        result = eval(expression, {"__builtins__": {}}, {})
        return f"{expression} = {result}"
    except Exception as e:
        return f"Calculation error: {e}"


@tool
def search_student_memory(query: str) -> str:
    """Searches stored long-term SQLite memories about the student."""
    memories = get_all_memories()
    if not memories:
        return "No matching memories found."
    q_words = {w.lower() for w in query.split() if len(w) > 2}
    matched = [m for m in memories if any(w in m.lower() for w in q_words)]
    items = matched if matched else memories
    return "\n".join(f"- {item}" for item in items)


@tool
def search_university_knowledge(query: str) -> str:
    """Searches the NSBM Computing Awards Handbook RAG knowledge base for degree programs, modules, and careers."""
    docs = retriever.invoke(query)
    if not docs:
        return "No relevant university handbook documents found."
    formatted = []
    for d in docs:
        src = d.metadata.get("source", "handbook.pdf")
        page = d.metadata.get("page", "?")
        formatted.append(f"\n{d.page_content.strip()}")
    return "\n\n---\n\n".join(formatted)


tools = [calculate_expression, search_student_memory, search_university_knowledge]
tool_map = {t.name: t for t in tools}

llm_plain = ChatOllama(model="llama3.2:3b", temperature=0)
llm_agent = ChatOllama(model="llama3.2:3b", temperature=0).bind_tools(tools)

SYSTEM_PROMPT = (
    "You are an Intelligent Student AI Agent with short-term memory, SQLite long-term memory, "
    "a calculator tool, and a university RAG knowledge tool. "
    "Use search_university_knowledge for questions about NSBM degree programs, modules, or careers. "
    "Use search_student_memory when asked about personal details or past saved info. "
    "Use calculate_expression for math."
)


def normalize_tool_call(call: dict):
    name = call["name"]
    raw_args = call.get("args") or {}
    if isinstance(raw_args, dict):
        if "function" in raw_args and isinstance(raw_args["function"], str):
            name = raw_args["function"]
        if "parameters" in raw_args and isinstance(raw_args["parameters"], dict):
            raw_args = raw_args["parameters"]
        elif "arguments" in raw_args and isinstance(raw_args["arguments"], dict):
            raw_args = raw_args["arguments"]
    return name, raw_args


def extract_json_tool_call(text: str):
    match = re.search(r"\{.*\}", text.strip(), re.DOTALL)
    if not match:
        return None
    try:
        data = json.loads(match.group(0))
    except Exception:
        return None
    if isinstance(data, dict) and "name" in data:
        args = data.get("arguments") or data.get("parameters") or data.get("args") or {}
        if not args:
            args = {k: v for k, v in data.items() if k != "name"}
        return data["name"], args
    return None


def run_agent():
    print("========================================")
    print("INTELLIGENT STUDENT AI AGENT")
    print("SHORT-TERM MEMORY + SQLITE + CHROMADB RAG")
    print("========================================")
    short_term_history: list = []

    while True:
        user_input = input("\nYou: ").strip()
        if user_input.lower() in {"exit", "quit"}:
            break
        if not user_input:
            continue

        saved_facts = extract_and_save_memories(llm_plain, user_input)
        if saved_facts:
            print("[NEW MEMORIES DETECTED]")
            for fact in saved_facts:
                print(f"[SAVED] {fact}")
        else:
            print("[MEMORY] No new information to save.")

        turn_messages = [SystemMessage(content=SYSTEM_PROMPT)] + short_term_history + [
            HumanMessage(content=user_input)
        ]
        response = llm_agent.invoke(turn_messages)
        turn_messages.append(response)

        if response.tool_calls:
            for call in response.tool_calls:
                name, args = normalize_tool_call(call)
                print(f"[TOOL SELECTED] {name}")
                print(f"[TOOL ARGUMENTS] {args}")
                result = tool_map[name].invoke(args) if name in tool_map else f"Unknown tool '{name}'."
                print(f"[TOOL RESULT] {result}")
                turn_messages.append(ToolMessage(content=str(result), tool_call_id=call["id"]))

            final_response = llm_agent.invoke(turn_messages)
            reply = final_response.content
        else:
            parsed = extract_json_tool_call(response.content)
            if parsed:
                name, args = parsed
                print(f"[TOOL SELECTED] {name}")
                print(f"[TOOL ARGUMENTS] {args}")
                result = tool_map[name].invoke(args) if name in tool_map else f"Unknown tool '{name}'."
                print(f"[TOOL RESULT] {result}")
                follow_up = llm_plain.invoke(
                    [
                        SystemMessage(content="Answer the user's question clearly using the provided tool result."),
                        HumanMessage(content=f"Question: {user_input}\nTool Result:\n{result}"),
                    ]
                )
                reply = follow_up.content
            else:
                reply = response.content

        short_term_history.append(HumanMessage(content=user_input))
        short_term_history.append(AIMessage(content=reply))
        print("[SHORT-TERM MEMORY] Conversation updated.")
        print(f"\nAgent: {reply}")


if __name__ == "__main__":
    run_agent()