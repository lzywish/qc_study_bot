# main_code.py
# Entry point for the study bot: sets up LangSmith tracing, loads a local
# Ollama chat model, builds a "deep agent" around it, and runs a quick test.

# --- Imports -----------------------------------------------------------------
# `import x` loads a whole module; you then use it as `x.something`.
# `from x import y` pulls just the name `y` out of module `x`, so you can use `y` directly.

import os          # standard library: access environment variables (os.environ)
import getpass     # standard library: read a secret from the keyboard without echoing it

from dotenv import load_dotenv                  # reads KEY=value lines from a .env file into os.environ
from langchain_ollama import ChatOllama         # LangChain wrapper that talks to a local Ollama server
from langchain.messages import HumanMessage     # a message object representing "the user said this"
from deepagents import create_deep_agent        # builds an agent (model + tools + planning loop)

from vision import clean_capture                # our own tool: strips noise/background from a capture


# --- Configuration -------------------------------------------------------------
# ALL_CAPS names are a Python convention meaning "constant - don't change this at runtime".
MODEL_NAME = "gemma4:26b"   # must match a model shown by `ollama list`


def setup_langsmith():
    """Turn on LangSmith tracing, asking for the API key only if we don't have one."""
    # load_dotenv() looks for a file called .env in the current folder and copies
    # its values into os.environ. It does nothing (and doesn't error) if there's no .env.
    load_dotenv()

    # os.environ behaves like a dictionary: os.environ["KEY"] = "value" sets a variable
    # for this process (and anything it launches). Values must be strings.
    os.environ["LANGSMITH_TRACING"] = "true"

    # BUG FIX: the old code always called getpass.getpass(), so you had to paste the
    # key on every run, and the prompt just said "Password:" with no hint what it was for.
    # .get("KEY") returns None instead of raising KeyError when the key is missing.
    # `not None` is True, so the `if` body runs only when the key isn't set yet.
    if not os.environ.get("LANGSMITH_API_KEY"):
        # getpass.getpass(prompt) shows `prompt` and hides what you type.
        os.environ["LANGSMITH_API_KEY"] = getpass.getpass("LangSmith API key: ")


def main():
    """Run a quick smoke test of the model and the agent."""
    setup_langsmith()

    # Create the chat model object. Keyword arguments (name=value) can be given in any order.
    # temperature controls randomness: 0 = most predictable, higher = more creative.
    model = ChatOllama(model=MODEL_NAME, temperature=0.3)

    # A list of tools (Python functions) the agent is allowed to call.
    # The agent reads each function's docstring and type hints to decide when and how to call it.
    tools = [clean_capture]

    # BUG FIX: the old code passed the string "ollama:gemma4:e2b" here, which built a
    # second, separate model and ignored the temperature set above. Passing the `model`
    # object means the agent uses exactly the model we configured.
    agent = create_deep_agent(model=model, tools=tools)

    # 1) Talk to the model directly. .invoke() sends one prompt and waits for the reply.
    response = model.invoke("Say hello in one sentence.")
    # The reply is an AIMessage object; .content holds the text.
    print("Model:", response.content)

    # 2) Talk to the agent. Agents take a dict with a "messages" list as input.
    # BUG FIX: the old code created the agent but never used it, and imported
    # HumanMessage without using it. Now both are used.
    result = agent.invoke({"messages": [HumanMessage(content="Say hello in one sentence.")]})
    # result["messages"] is the whole conversation; [-1] means "the last item" (the agent's final reply).
    print("Agent:", result["messages"][-1].content)


# __name__ is set to "__main__" only when you run this file directly
# (python main_code.py), not when another file imports it. This stops the
# code above from running (and prompting for keys) just because something imported it.
if __name__ == "__main__":
    main()
