# main_code.py
# Entry point for the study bot: it sets up LangSmith tracing, builds the main agent and runs a chat loop.
#
# The main agent combines Chain-of-Thought and ReAct in one agent, and can call:
#   ask_study_docs            the RAG agent from rag.py (answers from our notes, with sources)
#   clean_capture             the computer vision code from vision.py (removes noise and background)
#   take_photo                takes one still image from the webcam, so it can then be cleaned
#   add / multiply / divide   exact maths instead of guessing
#
# How CoT and ReAct are combined in one agent:
#   ReAct   create_agent's loop: think -> call a tool -> read the result -> repeat
#   CoT     the model's built-in thinking (reasoning=True) runs before each tool call,
#           and the system prompt makes it reason in numbered steps before its final "Answer:"
#
# Run from the qc_study_bot folder, with the venv active:
#   python main_code.py
#
# The study docs tool searches every file already indexed in Chroma.
# To add a file to the index, run python rag.py once and pick that file.

# Imports
# import x loads a whole module, which is then used as x.something.
# from x import y takes just the name y out of module x, so y can be used directly.

import os # Environment variables, file paths and folders
import getpass # Reads a secret from the keyboard without showing it on screen

import cv2 # OpenCV: camera access and saving images
from dotenv import load_dotenv # Reads KEY=value lines from a .env file into os.environ
from langchain.agents import create_agent # Builds a ReAct agent (model + tools + loop)
from langchain.agents.middleware import ModelCallLimitMiddleware, ToolCallLimitMiddleware # Limits on how many steps the agent can take
from langchain.messages import HumanMessage # A message object meaning "the user said this"
from langchain.tools import tool # Decorator that turns a Python function into a tool the agent can call
from langchain_ollama import ChatOllama # LangChain wrapper that talks to a local Ollama server
from langgraph.checkpoint.memory import InMemorySaver # Remembers the conversation between turns

# Reuse our own modules. Importing them is safe, since both files keep their "run" code under
# if __name__ == "__main__":, so nothing starts just because we import them.
import rag
from vision import clean_capture


def setup_langsmith():
    """Turn on LangSmith tracing, asking for the API key only if we don't have one."""
    # load_dotenv() looks for a .env file in the current folder and copies its values into os.environ.
    # If there is no .env file, it does nothing (and does not raise an error).
    load_dotenv()

    # os.environ works like a dictionary: os.environ["KEY"] = "value" sets a variable
    # for this program (and anything it launches). Values have to be strings.
    os.environ["LANGSMITH_TRACING"] = "true"

    # .get("KEY") returns None instead of raising a KeyError when the key is missing.
    # not None is True, so the if block only runs when the key has not been set yet.
    if not os.environ.get("LANGSMITH_API_KEY"):
        # getpass.getpass(prompt) shows the prompt and hides what is typed
        os.environ["LANGSMITH_API_KEY"] = getpass.getpass("LangSmith API key: ")


# 1. The RAG agent as one tool
# The RAG agent is a whole agent of its own (search -> chunk analysts -> answer).
# But to the main agent it looks like a single tool: a question goes in and a cited answer comes out.
# It is only built the first time it is needed (lazy loading), so the chat starts quickly.

_rag_agent = None # Filled in on first use


def get_rag_agent():
    """Build the RAG agent once, then reuse it."""
    global _rag_agent # global lets this function change the variable defined above
    if _rag_agent is None:
        print("  [loading study-docs agent...]")
        store = rag.open_vector_store() # Opens the existing Chroma database without re-embedding anything
        _rag_agent = rag.build_agent(store) # No file filter, so it searches everything indexed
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
    answer = result["messages"][-1].text # The RAG agent's final message
    return answer or "The study-docs agent returned no answer."


# 2. Vision tools

CAPTURE_DIR = os.path.join("temp", "captures") # Where take_photo saves its pictures

# clean_capture already has a full docstring explaining every method, so we wrap it as it is.
# parse_docstring is left off, since its nested "method" list does not fit the strict Args: format,
# but the whole docstring is still shown to the model.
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
        for _ in range(5): # The first few frames are often dark while the camera adjusts, so we skip them
            ok, frame = camera.read()
    finally:
        camera.release() # Always free the camera, even if reading crashed
    if not ok:
        return "Error: the camera did not return an image."

    os.makedirs(CAPTURE_DIR, exist_ok=True) # exist_ok=True means no error if the folder already exists
    count = len(os.listdir(CAPTURE_DIR)) # Number the photos so a new one does not overwrite an old one
    path = os.path.join(CAPTURE_DIR, f"photo_{count + 1}.png")
    cv2.imwrite(path, frame)
    return f"Saved photo to {path}"


# 3. Maths tools
# Plain @tool (without parse_docstring) is enough here, since the one-line docstring
# and the type hints tell the model everything it needs.

@tool
def add(a: float, b: float) -> float:
    """Add two numbers a and b."""
    return a + b


@tool
def multiply(a: float, b: float) -> float:
    """Multiply two numbers a and b."""
    return a * b


@tool
def divide(a: float, b: float) -> float | str:
    """Divide a by b. b must not be zero."""
    # Dividing by zero raises a ZeroDivisionError, which would crash the whole chat loop,
    # so we return an error message instead, which the agent can read and explain to the user
    if b == 0:
        return "Error: cannot divide by zero."
    return a / b


TOOLS = [ask_study_docs, clean_capture_tool, take_photo, add, multiply, divide] # Every tool the main agent can call


# 4. The prompt: this is where CoT and ReAct meet

SYSTEM_PROMPT = """You are the user's study and quality-control assistant.

How to work (think, act, check):
1. Think about what you need next and which tool gives it, then call that tool.
   Always call tools through tool calls, never by writing the tool's name in your reply.
2. Read the tool's result, then decide the next step. Repeat until you can answer.
3. Before the final answer, reason step by step in a few short numbered lines,
   then give the answer on a line starting with "Answer:".

Which tool to use:
- Any technical question (science, engineering or maths concepts, definitions, formulas,
  theorems, physical data), and anything about the user's notes, course material or
  documents -> ask_study_docs, EVEN IF you think you already know the answer.
  The user's documents are the source of truth for these. Cite the sources it returns.
  Never answer these from memory.
- The user wants a new picture from the camera -> take_photo.
- An image or video whose background or noise should be removed -> clean_capture.
  Start with method="auto". If it returns ok=False, read the error and try the
  method it suggests. Report the cutout_path and the object's size.
- Arithmetic with more than single digits -> add / multiply / divide.
- Everyday, non-technical questions that need none of the above (e.g. general knowledge,
  small talk) -> answer directly, no tool.

If a tool returns an error, say what went wrong in one line and suggest a fix
(for example a wrong file path). Never invent file paths or document content."""


# 5. Build the main agent

def build_main_agent():
    """Create the main agent with every tool, step limits and conversation memory."""
    # temperature controls randomness: 0 = most predictable, higher = more creative.
    # reasoning=True turns on the model's built-in thinking (chain-of-thought). The thinking is returned separately,
    # in additional_kwargs["reasoning_content"], so it no longer gets mixed into the reply and the tool calls.
    # Before this, the prompt asked for a "Thought:" line before each tool call, and the small model often wrote that
    # line and then stopped without actually calling the tool.
    llm = ChatOllama(model=rag.CHAT_MODEL, temperature=0.2, num_ctx=rag.NUM_CTX, reasoning=True) # Same model and context size as rag.py

    return create_agent(
        model=llm,
        tools=TOOLS,
        system_prompt=SYSTEM_PROMPT,
        middleware=[
            # Limits on the number of steps, so a confused model cannot loop forever
            ModelCallLimitMiddleware(run_limit=8, exit_behavior="end"),
            ToolCallLimitMiddleware(run_limit=8),
            ToolCallLimitMiddleware(tool_name="ask_study_docs", run_limit=3), # Lower limit for the RAG tool, since it is slow
        ],
        checkpointer=InMemorySaver(), # Remembers the conversation while the program runs
    )


def show_steps(messages, start: int) -> None:
    """Print the model's thinking and tool calls from this turn, so you can watch the ReAct loop."""
    for msg in messages[start:]:
        if msg.type == "ai":
            # getattr(obj, name, default) reads an attribute, or gives the default if it is missing
            tool_calls = getattr(msg, "tool_calls", None) or []
            # The model's built-in thinking (from reasoning=True), shortened to its first 150 characters on one line
            thinking = msg.additional_kwargs.get("reasoning_content", "")
            if thinking and tool_calls:
                print(f"  (thinking) {thinking.strip().replace(chr(10), ' ')[:150]}...")
            for call in tool_calls:
                print(f"  -> calling {call['name']}({call['args']})")
        elif msg.type == "tool":
            preview = str(msg.content).replace("\n", " ")[:120] # First 120 characters, on one line
            print(f"  <- {getattr(msg, 'name', None) or 'tool'}: {preview}")


# 6. Chat loop

def main():
    """Build the main agent and chat with it until the user types 'quit'."""
    setup_langsmith()
    agent = build_main_agent()

    # The checkpointer remembers each conversation by its thread_id,
    # so using the same ID every turn means the agent remembers what was said earlier.
    config = {"configurable": {"thread_id": "main"}}
    print("Main agent ready. Ask about your notes, give an image/video path, or ask anything.")
    print("Type 'quit' to exit.")

    seen = 0 # Number of messages that have already been shown
    while True:
        text = input("\nYou: ").strip()
        if text.lower() in {"quit", "exit", "q"}:
            break
        if not text:
            continue # Empty line, so just ask again

        # Agents take a dict with a "messages" list as their input
        result = agent.invoke({"messages": [{"role": "user", "content": text}]}, config=config)
        messages = result["messages"] # The whole conversation so far, not just this turn
        show_steps(messages, seen) # Print only this turn's tool calls
        print("\nAgent:", messages[-1].text) # [-1] is the last item, which is the agent's final reply
        seen = len(messages)


# __name__ is "__main__" only when this file is run directly (python main_code.py), not when another file imports it.
# This stops the code above from running (and asking for keys) just because something imported it.
if __name__ == "__main__":
    main()
