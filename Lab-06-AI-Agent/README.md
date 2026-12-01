# Lab 06: Building a Tool-Using AI Agent with Ollama, Memory, RAG & Workflow Automation

## Course & Module
- **Course:** PUSL 3205 — Large Language Models and Generative AI
- **Topic:** Tool-Using AI Agents, Short-Term & SQLite Long-Term Memory, RAG Integration, Google Calendar API & n8n Workflows

## Environment & Models
- **Virtual Environment:** `rag_env` (Python 3.12) in `../Lab-05-RAG/rag_env` with `langchain`, `langchain-ollama`, `langchain-chroma`, `pyautogui`, `pygetwindow`, and `psutil`
- **LLM:** `llama3.2:3b` via Ollama
- **Embedding Model:** `qwen3-embedding:0.6b` via Ollama (connected to Lab 5 ChromaDB vector store)

## Implementation Summary
- **Multi-Tool Desktop Agent (`agent_tools.py`):** Implements tool calling with `llama3.2:3b` for Windows Calculator, current date/time, Notepad automation, directory file search, text file creation, and system specifications.
- **Memory & RAG Agent (`mem_rag_agent.py`):** Combines short-term session history, persistent SQLite long-term memory (`student_memory.db`), a `search_student_memory` tool, a `search_university_knowledge` RAG tool over the NSBM Computing Awards Handbook, and a calculator tool.
- **Calendar & n8n Automation (Parts D & E):** Covers Google Calendar API & OAuth setup along with local Docker-hosted `n8n` (`localhost:5678`) workflows connecting `Ollama Chat Model`, `Simple Memory`, and Google Calendar tools.

## Key Observations & Limitations
- Smaller local models (`llama3.2:3b`) sometimes emit wrapped or text-formatted JSON tool calls, requiring argument normalization and JSON fallback handling in Python.
- Combining SQLite memory with RAG and external tools makes local agents helpful for personal and academic workflows, while strict retrieval thresholds and multi-step tool orchestration benefit from careful prompt and retriever tuning.