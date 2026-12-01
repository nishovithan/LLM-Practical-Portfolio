## Lab 06 – Constructing A Tool-Using AI Agent (with Ollama, Memory & Workflow Automation)

Course & Module
PUSL 3205: Large Language and Generative AI.
Module: Tool-Using AI Agents; Short and Long Term (SQLite) Memory; RAG; Google Calendar API alongside n8n Workflow Automation.

Environment and Models
Environment: Python 3.12 ‘rag_env’ Virtual Environment at `../Lab-05-RAG/rag_env`. Packages include langchain, langchain-ollama, langchain-chroma and pyautogui, pygetwindow and psutil.
LLM: llama3.2:3b (Ollama).
Embedding Model: qwen3-embedding:0.6b (Ollama), linked to Lab 5’s ChromaDB vector database.

Design Overview Multi-Tool Desktop Agent (agent_tools.py) A tool invoking agent which uses the llama3.2:3b LLM to interface with Windows Calculator, date/time, Notepad, file directory search, text file production and machine specification.
Memory and RAG agent (mem_rag_agent.py)
An agent utilising both short term and SQLite long-term memory (student_memory.db). This also includes a search_student_memory function, alongside a search_university_knowledge RAG function which draws upon the NSBM Computing Awards Handbook and a calculator tool.
Calendar and n8n automation (Parts D and E) Google Calendar API and its OAuth authentication. Local Docker hosted n8n application (accessible at localhost:5678) which links together the Ollama Chat Model, Simple Memory and Google Calendar tools within its workflow(s).
Key Points and Issues
Although compact local models such as llama3.2:3b can on occasion return ‘pretty printed’ JSON when invoking tools, arguments need to be standardised and there should also be a mechanism for defaulting to JSON.
Whilst local agents can effectively utilise SQLite, RAG and external tools, precise control of the RAG retrieval process and the coordination of multiple tools is improved by diligently optimising prompts and retrievers.
