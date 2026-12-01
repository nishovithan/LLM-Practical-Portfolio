import os
import time
import glob
import platform
import subprocess
from datetime import datetime
import psutil
import pyautogui
from langchain_ollama import ChatOllama
from langchain_core.tools import tool
from langchain_core.messages import SystemMessage, HumanMessage, ToolMessage


@tool
def open_calculator(expression: str) -> str:
    """Opens Windows Calculator and enters a mathematical expression like '7*4' or '25*4'."""
    subprocess.Popen("calc.exe")
    time.sleep(1.5)
    clean_expr = expression.replace(" ", "")
    pyautogui.write(clean_expr, interval=0.1)
    pyautogui.press("enter")
    return f"Entered '{clean_expr}' into Windows Calculator."


@tool
def get_current_datetime() -> str:
    """Retrieves the current date and time."""
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S (%A)")


@tool
def write_in_notepad(text: str) -> str:
    """Opens Windows Notepad and types the provided text."""
    subprocess.Popen("notepad.exe")
    time.sleep(1.5)
    pyautogui.write(text, interval=0.05)
    return f"Opened Notepad and wrote: '{text}'"


@tool
def search_files(directory: str, pattern: str) -> str:
    """Searches for files matching a pattern (e.g., '*.pdf' or '*report*') inside a directory."""
    if not os.path.exists(directory):
        return f"Directory not found: {directory}"
    matches = glob.glob(os.path.join(directory, "**", pattern), recursive=True)
    if not matches:
        return f"No files matching '{pattern}' found in {directory}."
    return "Found files:\n" + "\n".join(matches[:20])


@tool
def create_text_file(file_path: str, content: str) -> str:
    """Creates a text file at the specified file_path and writes the provided content into it."""
    os.makedirs(os.path.dirname(os.path.abspath(file_path)), exist_ok=True)
    with open(file_path, "w", encoding="utf-8") as f:
        f.write(content)
    return f"Successfully created file '{file_path}' with content: '{content}'"


@tool
def get_system_info() -> str:
    """Retrieves operating system, processor, and RAM memory specifications."""
    ram_gb = round(psutil.virtual_memory().total / (1024 ** 3), 2)
    return (
        f"OS: {platform.system()} {platform.release()} ({platform.version()})\n"
        f"Processor: {platform.processor()}\n"
        f"CPU Cores: {psutil.cpu_count(logical=True)}\n"
        f"Total RAM: {ram_gb} GB"
    )


tools = [
    open_calculator,
    get_current_datetime,
    write_in_notepad,
    search_files,
    create_text_file,
    get_system_info,
]
tool_map = {t.name: t for t in tools}

llm = ChatOllama(model="llama3.2:3b", temperature=0).bind_tools(tools)

SYSTEM_PROMPT = (
    "You are a helpful desktop AI assistant. Always use the appropriate tool when asked to "
    "calculate math, check date/time, open Notepad, search files, create text files, or show computer specs. "
    "Pass tool arguments directly as flat fields (for example: {\"text\": \"Hello Students\"})."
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

    # Fallback if model passed a single expected arg under a generic key
    expected_fields = list(tool_map[name].args.keys()) if name in tool_map else []
    if len(expected_fields) == 1 and expected_fields[0] not in raw_args and isinstance(raw_args, dict):
        for v in raw_args.values():
            if isinstance(v, (str, int, float, bool)):
                raw_args = {expected_fields[0]: v}
                break

    return name, raw_args


def run_agent():
    print("=== Tool-Using AI Agent (type 'exit' to quit) ===")
    while True:
        user_input = input("\nYou: ").strip()
        if user_input.lower() in {"exit", "quit"}:
            break
        if not user_input:
            continue

        messages = [SystemMessage(content=SYSTEM_PROMPT), HumanMessage(content=user_input)]
        response = llm.invoke(messages)
        messages.append(response)

        if response.tool_calls:
            for call in response.tool_calls:
                name, args = normalize_tool_call(call)
                print(f"[TOOL SELECTED] {name}")
                print(f"[TOOL ARGUMENTS] {args}")

                if name not in tool_map:
                    result = f"Unknown tool '{name}'."
                else:
                    try:
                        result = tool_map[name].invoke(args)
                    except Exception as e:
                        result = f"Tool execution error: {e}"

                print(f"[TOOL RESULT] {result}")
                messages.append(ToolMessage(content=str(result), tool_call_id=call["id"]))

            final_response = llm.invoke(messages)
            print(f"\nAgent: {final_response.content}")
        else:
            print(f"\nAgent: {response.content}")


if __name__ == "__main__":
    run_agent()