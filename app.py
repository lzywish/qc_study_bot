# app.py
# Streamlit web interface for the study and quality-control assistant.
# Reuses the agent from main_code.py and the indexing code from rag.py, so the
# agent itself is unchanged: this file only adds a chat page around it.
#
# Features:
#   - chat with the main agent, with a "Steps" panel showing its tool calls
#   - upload notes/PDFs/images and add them to the knowledge base
#   - upload an image or video, which the agent is told about so it can clean it
#   - conversation history: every conversation is saved to data/conversations/,
#     listed in the sidebar, and can be reopened (even after a restart) or deleted
#
# Run from the qc_study_bot folder, with the venv active:
#   streamlit run app.py

import json
import os
import re
import uuid
from datetime import datetime

import streamlit as st
from dotenv import load_dotenv

import main_code
import rag

st.set_page_config(page_title="QC Study Assistant", page_icon="🔧", layout="wide")

UPLOAD_DIR = os.path.join("temp", "uploads")          # where uploaded images/videos are saved
CONVO_DIR = os.path.join("data", "conversations")     # one JSON file per saved conversation


# --- Setup ---------------------------------------------------------------------

@st.cache_resource   # build the agent once per server, not on every rerun of the page
def get_agent():
    # main_code.setup_langsmith() asks for a key with getpass, which would block a web app.
    # Here tracing is only switched on if a key is already in .env.
    load_dotenv()
    if os.environ.get("LANGSMITH_API_KEY"):
        os.environ["LANGSMITH_TRACING"] = "true"
    return main_code.build_main_agent()


# st.session_state survives page reruns for this browser tab.
if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())   # one conversation memory per conversation
if "history" not in st.session_state:
    st.session_state.history = []        # what to redraw: role, text, steps, images
if "announced_capture" not in st.session_state:
    st.session_state.announced_capture = None   # uploaded file the agent has already been told about

agent = get_agent()


def agent_config():
    return {"configurable": {"thread_id": st.session_state.thread_id}}


# --- Conversation history (saved to disk) ---------------------------------------

def convo_file(thread_id):
    return os.path.join(CONVO_DIR, f"{thread_id}.json")


def save_conversation():
    """Write the current conversation to data/conversations/<thread_id>.json."""
    history = st.session_state.history
    if not history:
        return
    first_question = next((e["text"] for e in history if e["role"] == "user"), "New conversation")
    title = first_question if len(first_question) <= 50 else first_question[:47] + "..."
    os.makedirs(CONVO_DIR, exist_ok=True)
    data = {
        "thread_id": st.session_state.thread_id,
        "title": title,
        "updated": datetime.now().isoformat(timespec="seconds"),
        "history": history,
    }
    with open(convo_file(st.session_state.thread_id), "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def list_conversations():
    """Every saved conversation, newest first. Broken files are skipped."""
    if not os.path.isdir(CONVO_DIR):
        return []
    convos = []
    for name in os.listdir(CONVO_DIR):
        if not name.endswith(".json"):
            continue
        try:
            with open(os.path.join(CONVO_DIR, name), encoding="utf-8") as f:
                convos.append(json.load(f))
        except (OSError, json.JSONDecodeError):
            continue
    return sorted(convos, key=lambda c: c.get("updated", ""), reverse=True)


def switch_to(thread_id=None, history=None):
    """Open a saved conversation, or start a new one when thread_id is None."""
    st.session_state.thread_id = thread_id or str(uuid.uuid4())
    st.session_state.history = history or []
    st.session_state.announced_capture = None


def agent_message_count():
    """How many messages the agent's memory holds for the current conversation."""
    state = agent.get_state(agent_config())
    return len(state.values.get("messages", []))


# --- Helpers -------------------------------------------------------------------

def extract_steps(messages):
    """Turn this turn's tool calls and results into short lines for the 'Steps' panel."""
    steps, images = [], []
    for msg in messages:
        if msg.type == "ai":
            for call in getattr(msg, "tool_calls", None) or []:
                steps.append(f"→ **{call['name']}** `{call['args']}`")
        elif msg.type == "tool":
            content = str(msg.content)
            steps.append(f"← {getattr(msg, 'name', None) or 'tool'}: {content[:300]}")
            # clean_capture returns a dict with cutout_path; show that image in the chat.
            match = re.search(r"['\"]cutout_path['\"]\s*:\s*['\"]([^'\"]+)['\"]", content)
            if match and os.path.isfile(match.group(1)):
                images.append(os.path.normpath(match.group(1)))
    return steps, images


def draw_message(entry):
    with st.chat_message(entry["role"]):
        st.markdown(entry["text"])
        for path in entry.get("images", []):
            if os.path.isfile(path):   # an old conversation's image may have been deleted since
                st.image(path, caption=os.path.basename(path), width=300)
        if entry.get("steps"):
            with st.expander(f"Steps ({len(entry['steps'])})"):
                for line in entry["steps"]:
                    st.markdown(line)


# --- Sidebar: documents and captures ---------------------------------------------

capture_path = None
with st.sidebar:
    st.header("Study documents")
    docs = st.file_uploader(
        "Add notes or PDFs to the knowledge base",
        type=["pdf", "md", "txt", "png", "jpg", "jpeg"],
        accept_multiple_files=True,
    )
    if docs and st.button("Index documents"):
        os.makedirs(rag.DOCS_DIR, exist_ok=True)
        paths = []
        for f in docs:
            path = rag.DOCS_DIR / f.name
            path.write_bytes(f.getvalue())
            paths.append(path)
        with st.spinner("Indexing (OCR and embedding can take a while)..."):
            rag.build_vector_store(paths)   # skips files that are already indexed
        # The RAG agent builds its BM25 keyword index once, when it is first created,
        # so drop it: the next question rebuilds it with the new chunks included.
        main_code._rag_agent = None
        st.success(f"Indexed {len(paths)} file(s).")

    st.header("Image or video to clean")
    capture = st.file_uploader(
        "Upload a capture", type=["png", "jpg", "jpeg", "bmp", "mp4", "avi", "mov"]
    )
    if capture:
        os.makedirs(UPLOAD_DIR, exist_ok=True)
        capture_path = os.path.join(UPLOAD_DIR, capture.name)
        with open(capture_path, "wb") as out:
            out.write(capture.getvalue())
        st.caption(f"Saved to `{capture_path}`. The agent will be told about it with your next message.")
        if capture.type and capture.type.startswith("image"):
            st.image(capture_path, width=200)


# --- Main chat -----------------------------------------------------------------

st.title("Study and quality-control assistant")
st.caption("Ask about your notes, clean an uploaded capture, or do exact maths. Runs fully offline.")

for entry in st.session_state.history:
    draw_message(entry)

prompt = st.chat_input("Ask a question...")
if prompt:
    user_entry = {"role": "user", "text": prompt}
    earlier = list(st.session_state.history)   # the conversation before this message
    st.session_state.history.append(user_entry)
    draw_message(user_entry)

    # Tell the agent about a newly uploaded capture once, so it does not have to guess the path.
    agent_text = prompt
    if capture_path and capture_path != st.session_state.announced_capture:
        agent_text += f"\n\n(Uploaded file: {capture_path})"
        st.session_state.announced_capture = capture_path

    with st.spinner("Thinking..."):
        try:
            before = agent_message_count()
            inputs = []
            if before == 0 and earlier:
                # The agent's memory is empty for a conversation that has history: the server was
                # restarted since it was saved. Replay the earlier text turns so the agent has the context.
                inputs = [{"role": e["role"], "content": e["text"]} for e in earlier if not e.get("error")]
            inputs.append({"role": "user", "content": agent_text})

            result = agent.invoke({"messages": inputs}, config=agent_config())
            messages = result["messages"]   # the whole conversation so far
            steps, images = extract_steps(messages[before:])   # only this turn (replayed turns have no tool calls)
            reply = messages[-1].text or "_(no answer returned)_"
            failed = False
        except Exception as e:   # show the error in the page instead of crashing it
            steps, images = [], []
            reply = f"Something went wrong: `{e}`"
            failed = True

    agent_entry = {"role": "assistant", "text": reply, "steps": steps, "images": images}
    if failed:
        agent_entry["error"] = True   # not replayed to the agent later
    st.session_state.history.append(agent_entry)
    draw_message(agent_entry)
    save_conversation()


# --- Sidebar: conversation history -------------------------------------------------
# Drawn last, so a conversation started by the message above already shows in the list.

with st.sidebar:
    st.divider()
    st.header("Conversations")
    if st.button("➕ New conversation", use_container_width=True):
        switch_to()
        st.rerun()

    convos = list_conversations()
    if not convos:
        st.caption("No saved conversations yet.")
    for convo in convos:
        tid = convo.get("thread_id")
        if not tid:
            continue
        is_current = tid == st.session_state.thread_id
        when = convo.get("updated", "")[:16].replace("T", " ")
        label = f"{'▶ ' if is_current else ''}{convo.get('title', 'Untitled')}"
        if st.button(label, key=f"open_{tid}", help=when, disabled=is_current, use_container_width=True):
            switch_to(tid, convo.get("history", []))
            st.rerun()

    if os.path.isfile(convo_file(st.session_state.thread_id)):
        with st.popover("🗑 Delete this conversation", use_container_width=True):
            st.write("This permanently deletes the saved conversation.")
            if st.button("Delete", type="primary"):
                os.remove(convo_file(st.session_state.thread_id))
                switch_to()
                st.rerun()
