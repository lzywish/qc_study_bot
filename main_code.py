# main_code.py
# Entry point for the study bot: sets up LangSmith tracing, builds the MAIN agent
# and runs a chat loop.
#
# The main agent is Chain-of-Thought + ReAct in one agent, which can call:
#   - ask_study_docs  -> your RAG agent from rag.py (answers from your notes, with sources)
#   - clean_capture   -> your computer-vision code from vision.py (removes noise/background)
#   - take_photo      -> grabs one still image from the webcam, so it can then be cleaned
#   - add / multiply / divide -> exact maths instead of guessing
#
# How CoT and ReAct are combined in ONE agent:
#   - ReAct = create_agent's loop: think -> call a tool -> read the result -> repeat.
#   - CoT   = the system prompt makes the model write a short "Thought:" before each
#             tool call, and reason in numbered steps before its final "Answer:".
#
# Run from the qc_study_bot folder, with the venv active:
#   python main_code.py
#
# The study-docs tool searches every file already indexed in Chroma.
# To add a file to the index, run `python rag.py` once and pick it.

# --- Imports -----------------------------------------------------------------
# `import x` loads a whole module; you then use it as `x.something`.
# `from x import y` pulls just the name `y` out of module `x`, so you can use `y` directly.

import os          # standard library: environment variables, file paths, folders
import getpass     # standard library: read a secret from the keyboard without echoing it

import cv2                                      # OpenCV: camera access and image saving
from dotenv import load_dotenv                  # reads KEY=value lines from a .env file into os.environ
from langchain.agents import create_agent       # builds a ReAct agent (model + tools + loop)
from langchain.agents.middleware import ModelCallLimitMiddleware, ToolCallLimitMiddleware
from langchain.messages import HumanMessage     # a message object representing "the user said this"
from langchain.tools import tool                # decorator that turns a Python function into an agent tool
from langchain_ollama import ChatOllama         # LangChain wrapper that talks to a local Ollama server
from langgraph.checkpoint.memory import InMemorySaver   # remembers the conversation between turns

# Reuse your own modules. Importing is safe: both files keep their "run" code under
# `if __name__ == "__main__":`, so nothing starts just because we import them.
import rag
from vision import clean_capture


def setup_langsmith():
    """Turn on LangSmith tracing, asking for the API key only if we don't have one."""
    # load_dotenv() looks for a file called .env in the current folder and copies
    # its values into os.environ. It does nothing (and doesn't error) if there's no .env.
    load_dotenv()

    # os.environ behaves like a dictionary: os.environ["KEY"] = "value" sets a variable
    # for this process (and anything it launches). Values must be strings.
    os.environ["LANGSMITH_TRACING"] = "true"

    # .get("KEY") returns None instead of raising KeyError when the key is missing.
    # `not None` is True, so the `if` body runs only when the key isn't set yet.
    if not os.environ.get("LANGSMITH_API_KEY"):
        # getpass.getpass(prompt) shows `prompt` and hides what you type.
        os.environ["LANGSMITH_API_KEY"] = getpass.getpass("LangSmith API key: ")


# --- 1. The RAG agent as ONE tool ------------------------------------------------
# The RAG agent is a whole agent of its own (search -> chunk analysts -> answer).
# To the main agent it looks like a single tool: question in, cited answer out.
# It is built the first time it's needed ("lazy"), so the chat starts fast.

_rag_agent = None   # filled in on first use


def get_rag_agent():
    """Build the RAG agent once, then reuse it."""
    global _rag_agent   # `global` lets this function change the variable defined above
    if _rag_agent is None:
        print("  [loading study-docs agent...]")
        store = rag.open_vector_store()     # opens the existing Chroma database, no re-embedding
        _rag_agent = rag.build_agent(store) # no file filter: search everything indexed
    return _rag_agent


@tool(parse_docstring=True)
def ask_study_docs(question: str) -> str:
    """Answer a question from the user's own study notes, PDFs and scanned images, with sources.

    Use this for anything about the user's course material, notes, definitions,
    procedures or standards in their documents. Do not use it for plain maths or
    for cleaning up images.

    Args:
        question: The full question, written so it makes sense on its own.

    Returns:
        An answer built from the study documents, citing the source files.
    """
    result = get_rag_agent().invoke({"messages": [HumanMessage(content=question)]})
    answer = result["messages"][-1].text   # the RAG agent's final message
    return answer or "The study-docs agent returned no answer."


# --- 2. Vision tools ----------------------------------------------------------------

CAPTURE_DIR = os.path.join("temp", "captures")   # where take_photo saves its pictures

# clean_capture already has a full docstring explaining every method, so we wrap it
# as-is. (parse_docstring is left off because its nested "method" list doesn't fit
# the strict Args: format; the whole docstring is still shown to the model.)
clean_capture_tool = tool(clean_capture)


@tool(parse_docstring=True)
def take_photo(camera_index: int = 0) -> str:
    """Take one photo with the webcam and save it, so it can be cleaned or inspected.

    Args:
        camera_index: Which camera to use. 0 is the default webcam.

    Returns:
        The path of the saved photo, or an error message.
    """
    camera = cv2.VideoCapture(camera_index)
    if not camera.isOpened():
        return f"Error: could not open camera {camera_index}."
    try:
        for _ in range(5):              # the first few frames are often dark while the camera adjusts
            ok, frame = camera.read()
    finally:
        camera.release()                # always free the camera, even if reading crashed
    if not ok:
        return "Error: the camera did not return an image."

    # exist_ok=True: don't complain if the folder is already there.
    os.makedirs(CAPTURE_DIR, exist_ok=True)
    count = len(os.listdir(CAPTURE_DIR))
    path = os.path.join(CAPTURE_DIR, f"photo_{count + 1}.png")
    cv2.imwrite(path, frame)
    return f"Saved photo to {path}"


# --- 3. Maths tools ---------------------------------------------------------------
# Plain @tool (no parse_docstring) is enough: the one-line docstring and the
# type hints tell the model everything it needs.

@tool
def add(a: float, b: float) -> float:
    """Add two numbers a and b."""
    return a + b


@tool
def multiply(a: float, b: float) -> float:
    """Multiply two numbers a and b."""
    return a * b


@tool
def divide(a: float, b: float) -> float:
    """Divide a by b. b must not be zero."""
    return a / b


TOOLS = [ask_study_docs, clean_capture_tool, take_photo, add, multiply, divide]


# --- 4. The prompt: this is where CoT and ReAct meet ------------------------------

SYSTEM_PROMPT = """You are the user's study and quality-control assistant.

How to work (think, act, check):
1. Before EVERY tool call, write one short line starting with "Thought:" saying what
   you need next and why that tool gives it.
2. Call one tool, read its result, then decide the next step. Repeat until you can answer.
3. Before the final answer, reason step by step in a few short numbered lines,
   then give the answer on a line starting with "Answer:".

Which tool to use:
- Questions about the user's notes, course material or documents -> ask_study_docs.
  Cite the sources it returns. Never answer these from memory.
- The user wants a new picture from the camera -> take_photo.
- An image or video whose background or noise should be removed -> clean_capture.
  Start with method="auto". If it returns ok=False, read the error and try the
  method it suggests. Report the cutout_path and the object's size.
- Arithmetic with more than single digits -> add / multiply / divide.
- General questions that need none of the above -> answer directly, no tool.

If a tool returns an error, say what went wrong in one line and suggest a fix
(for example a wrong file path). Never invent file paths or document content."""


# --- 5. Build the main agent -------------------------------------------------------

def build_main_agent():
    """Create the main agent with every tool, step limits and conversation memory."""
    # temperature controls randomness: 0 = most predictable, higher = more creative.
    llm = ChatOllama(model=rag.CHAT_MODEL, temperature=0.2)   # same model as rag.py

    return create_agent(
        model=llm,
        tools=TOOLS,
        system_prompt=SYSTEM_PROMPT,
        middleware=[
            # Brakes so a confused model can't loop forever.
            ModelCallLimitMiddleware(run_limit=8, exit_behavior="end"),
            ToolCallLimitMiddleware(run_limit=8),
            ToolCallLimitMiddleware(tool_name="ask_study_docs", run_limit=3),  # RAG is slow
        ],
        checkpointer=InMemorySaver(),   # remembers the conversation while the program runs
    )


def show_steps(messages, start: int) -> None:
    """Print the tool calls from this turn, so you can watch the ReAct loop."""
    for msg in messages[start:]:
        if msg.type == "ai":
            # getattr(obj, name, default) reads an attribute, or gives `default` if it's missing.
            for call in getattr(msg, "tool_calls", None) or []:
                print(f"  -> calling {call['name']}({call['args']})")
        elif msg.type == "tool":
            preview = str(msg.content).replace("\n", " ")[:120]   # first 120 characters, on one line
            print(f"  <- {getattr(msg, 'name', None) or 'tool'}: {preview}")


# --- 6. Chat loop -----------------------------------------------------------------

def main():
    """Build the main agent and chat with it until the user types 'quit'."""
    setup_langsmith()
    agent = build_main_agent()

    # The checkpointer remembers each conversation by its thread_id;
    # using the same id every turn means the agent remembers what was said earlier.
    config = {"configurable": {"thread_id": "main"}}
    print("Main agent ready. Ask about your notes, give an image/video path, or ask anything.")
    print("Type 'quit' to exit.")

    seen = 0   # how many messages have already been shown
    while True:
        text = input("\nYou: ").strip()
        if text.lower() in {"quit", "exit", "q"}:
            break
        if not text:
            continue   # empty line: just ask again

        # Agents take a dict with a "messages" list as input.
        result = agent.invoke({"messages": [{"role": "user", "content": text}]}, config=config)
        messages = result["messages"]       # the WHOLE conversation so far, not just this turn
        show_steps(messages, seen)          # print only this turn's tool calls
        # [-1] means "the last item": the agent's final reply.
        print("\nAgent:", messages[-1].text)
        seen = len(messages)


# __name__ is set to "__main__" only when you run this file directly
# (python main_code.py), not when another file imports it. This stops the
# code above from running (and prompting for keys) just because something imported it.
if __name__ == "__main__":
    main()
