### First project on creating personalised AI

# Part 1 — Loading documents

Define variables (BASE_DIR, DOCS_DIR, CHROMA_DIR, TEXT_EXTENSIONS, model names, chunk settings)

**Function 1 — `load_text_files`**
- Define an empty list (`docs`)
- Walk through the folder and all subfolders (`rglob`)
- Filter: skip anything that isn't `.md` or `.txt`, skip blank files
- For each valid file: wrap its text + a small dict (`{"source": relative path}`) into a `Document`, and add it to the list
- Return the list

**Function 2 — `load_pdf_files`** (same idea as Function 1, but for PDFs)
- Same empty list + walk + filter pattern (checks for `.pdf` instead)
- Wrapped in try/except so one broken/unreadable PDF doesn't crash the whole run — it just gets skipped
- Loops through the PDF **page by page** (not just once per file), so one PDF can produce many `Document`s
- Each `Document`'s metadata includes both `"source"` and `"page"` (page number)
- Return the list

**Function 3 — `load_documents`**
- Combines Function 1's list + Function 2's list into one list
- Prints how many documents/pages were loaded
- Returns the combined list

# Part 2 — Splitting, embedding, storing

**Function 4 — `build_vector_store`**
- Creates an embedding model (Ollama)
- Creates/opens the Chroma vector store (saved to disk, so it persists between runs)
- **Calls Function 3 here** — this is the point where all of Part 1 actually runs
- If no documents were found, stops early and returns the empty store
- Splits every document into overlapping chunks (so long files become multiple smaller pieces)
- Gives each chunk a unique, repeatable ID (based on its source + page + count) — this prevents duplicate entries if the script is run again
- Embeds every chunk and saves it into ChromaDB
- Returns the vector store

# Part 3 — Agent (not yet summarised) 

P# Part 3 — Agent prompts and setup

Define three instruction text blocks (just plain multi-line strings, not code):
- `RAG_WORKFLOW_INSTRUCTIONS` — main agent's workflow: search first, delegate, synthesize, verify
- `CHUNK_ANALYST_INSTRUCTIONS` — helper AI's instructions: read one chunk file, extract facts, summarize under 300 words
- `SUBAGENT_DELEGATION_INSTRUCTIONS` — tells main agent how to hand work to the helper (one file per call, up to N in parallel)

Define `MAX_CONCURRENT_ANALYSTS = 3` — a number reused later to fill in the `{max_concurrent_analysts}` placeholder

# Part 4 — Building the agent

**Function 5 — `build_agent`** (takes the vector store as input)

- Creates a scratchpad "virtual filesystem" (`backend`) the agent can write to and read from

**Inner tool — `search_documents`** (defined inside `build_agent` so it can use `vector_store` and `backend`)
- Wrapped with `@tool(...)` so the AI is allowed to call it
- Searches the vector store for the 4 closest-matching chunks to the query
- Makes up a random batch ID so results from different searches don't overwrite each other
- Loops through each result:
  - Builds a filename like `/retrieved/<batch_id>/chunk_1.md`
  - Pulls out the source file (and page number, if it's a PDF)
  - Builds the file's content: a header showing where it's from + the actual text
- Saves all the chunk files into the scratchpad filesystem in one go
- Returns a short message listing how many chunks were saved and their file names

**Combining instructions**
- Glues `RAG_WORKFLOW_INSTRUCTIONS` + a divider line + `SUBAGENT_DELEGATION_INSTRUCTIONS` (with the number 3 filled in) into one long instructions string

**Describing the helper AI**
- Builds a dictionary (`chunk_analyst_subagent`) naming the helper, describing when to use it, and giving it its own instructions

**Setting up the chat model**
- Connects to the local Ollama chat model, with a fairly low "creativity" setting (temperature 0.3)

**Assembling everything**
- Calls `create_deep_agent(...)`, passing in: the model, the search tool, the scratchpad filesystem, the combined instructions, and the helper AI
- Returns the finished agent

# Part 5 — Running the script directly

Only runs if you execute this file directly (`python rag.py`), not if it's imported elsewhere:

1. Runs Part 1 + Part 2 (`build_vector_store()`) — loads files, splits, embeds, stores
2. Builds the agent (`build_agent(store)`)
3. Sends the agent an example question, wrapped in the format it expects
4. Goes through everything the agent returned, and prints out only the parts that have actual readable text (skipping internal tool-call steps)
