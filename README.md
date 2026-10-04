### First project on creating personalised AI

A local study and quality-control assistant. It answers questions from your own notes and
PDFs (RAG, with OCR for scanned pages), cleans up photos/videos of objects (computer vision),
and does exact maths, all through one main agent running on a local Ollama model.

# Project layout

```
qc_study_bot/
├── main_code.py        <- start here: the main agent (tools + prompt + chat loop)
├── rag.py              <- RAG pipeline: load (+ OCR) -> split -> embed -> store -> RAG agent
├── vision.py           <- webcam capture + image/video cleanup (clean_capture)
├── docs-rag-agent/     <- put your study files here (.md, .txt, .pdf, .png, .jpg, ...)
├── data/chroma_db/     <- the vector database (created automatically)
└── temp/               <- photos taken by the agent and cleaned images
```

# How to run

1. Install Ollama and pull the models:
   `ollama pull gemma4:26b` and `ollama pull nomic-embed-text`
2. Create the venv and install packages: `pip install -r requirements.txt`
3. Put your study files in `docs-rag-agent/`
4. Index them: `python rag.py`, then pick a file (or `a` for all).
   This also lets you chat with the RAG agent on its own.
5. Run the main agent: `python main_code.py`

Indexing is done once per file and saved in `data/chroma_db/`. Scanned PDFs are slow the first
time because every page goes through OCR (about 2 seconds per page).

# Part 1 — Loading documents, with OCR (`rag.py`)

Define variables (BASE_DIR, DOCS_DIR, CHROMA_DIR, TEXT_EXTENSIONS, IMAGE_EXTENSIONS, model names,
chunk settings, OCR settings, INDEX_VERSION)

**Function 1 — `list_document_files`**
- Walks through the folder and all subfolders (`rglob`)
- Keeps only supported files: `.md`, `.txt`, `.pdf` and images (`.png`, `.jpg`, `.tif`, ...)
- Returns them in alphabetical order

**Function 2 — `choose_files`**
- Prints a numbered menu of the files
- Keeps asking until you enter a valid number, or `a` for all files

**Function 3 — `source_name`**
- Turns a full path into a short one (e.g. `docs-rag-agent\MA1001.pdf`) that is stored with every chunk

**OCR — reading text out of images**

OCR happens **before** chunking. The splitter in Part 2 can only cut up text, so every scanned
page or image has to become text first.

```
Load (OCR scanned pages / images here) → Split → Embed → Store → Agent
```

- `ocr_image` — runs the RapidOCR engine (local, no API key) on an image. The engine returns
  separate text boxes, so this drops low-confidence ones and puts the rest back in reading
  order: top-to-bottom lines, left-to-right within a line
- `ocr_pdf_page` — draws one PDF page as an image (`pypdfium2`) and OCRs it

**Function 4 — `load_file`**
- Text files: read the text into one `Document`
- Image files: OCR the image into one `Document`
- PDFs: go **page by page**, so one PDF gives many `Document`s
  - If a page has almost no text layer (fewer than `OCR_MIN_PAGE_CHARS` characters), it's
    probably a scanned page, so it gets rendered and OCR'd instead
  - Keeps whichever gave more text
- Each `Document`'s metadata has `"source"`, `"page"` (PDFs only) and `"ocr": True` if the text came from OCR
- Wrapped in try/except so one broken file, or one page that fails OCR, doesn't crash the whole run

# Part 2 — Splitting, embedding, storing (`rag.py`)

**Function 5 — `open_vector_store`**
- Creates the embedding model (Ollama `nomic-embed-text`)
- Opens/creates the Chroma vector store, saved to disk so it persists between runs

**Function 6 — `is_indexed`**
- Checks whether a file already has chunks saved **with the current `INDEX_VERSION`**
- Files indexed by an older version (e.g. before OCR was added) count as "not indexed" and get redone

**Function 7 — `remove_file_chunks`**
- Deletes a file's old chunks before re-indexing, so no stale chunks are left behind

**Function 8 — `index_file`**
- Calls Function 4 (this is where OCR runs)
- Splits every document into overlapping chunks (1000 characters, 200 overlap)
- Stamps each chunk with `index_version`
- Gives each chunk a unique, repeatable ID (source + page + count), so re-running doesn't create duplicates
- Embeds and saves chunks in batches of 64, so Ollama isn't sent one huge request

**Function 9 — `build_vector_store`**
- For each chosen file: skips it if already indexed, otherwise runs Function 8

# Part 3 — RAG agent prompts and setup (`rag.py`)

Three instruction text blocks (plain multi-line strings, not code):
- `RAG_WORKFLOW_INSTRUCTIONS` — the RAG agent's workflow: plan, search first, delegate, synthesize, verify
- `CHUNK_ANALYST_INSTRUCTIONS` — the helper AI's instructions: read one chunk file, extract facts,
  summarize under 300 words, and allow for misread characters in OCR text
- `SUBAGENT_DELEGATION_INSTRUCTIONS` — how the RAG agent hands work to the helper (one file per call, up to N in parallel)

`MAX_CONCURRENT_ANALYSTS = 3` fills in the `{max_concurrent_analysts}` placeholder

# Part 4 — Building the RAG agent (`rag.py`)

**Function 10 — `build_agent`** (takes the vector store, and optionally the files to search)
- If files are given, builds a Chroma filter so search only looks inside them
- Creates a scratchpad "virtual filesystem" (`backend`) the agent can write to and read from

**Inner tool — `search_documents`** (defined inside `build_agent` so it can use `vector_store` and `backend`)
- Finds the 4 chunks closest in meaning to the query
- Saves each one as `/retrieved/<batch_id>/chunk_N.md` with a header showing the source, page,
  and a warning if the text came from OCR
- Returns the list of saved file names

**Assembling everything**
- Glues the instruction blocks together, describes the `chunk-analyst` helper, connects to the
  Ollama chat model (temperature 0.3) and calls `create_deep_agent(...)`

# Part 5 — Running `rag.py` directly

1. Lists the files and asks which one to study
2. Indexes them if needed (Part 1 + Part 2)
3. Builds the RAG agent, filtered to the chosen file(s)
4. Loops: asks for a question, runs the agent, prints its final answer, until you type `quit`

# Part 6 — Vision (`vision.py`): capturing and cleaning images

Define variables (IMAGE_EXTS, VIDEO_EXTS) — the file types the cleaner accepts

**Function 11 — `capture_images`**
- Grabs a set number of frames (default 10) from the webcam
- Skips any frame that fails to capture
- Saves each good frame as a PNG (`opencv0.png`, `opencv1.png`, ...)
- Prints how many images were actually saved

**Function 12 — `record_video`**
- Reads the webcam's width and height so the video file matches the frames
- Opens a video writer (`.mp4`) — stops early if it can't be opened
- Records frame by frame and shows a live preview window until you press `q`
- Wrapped in try/finally so the video file and window are always closed properly, even if something crashes

**Cleanup step functions** (small pieces, each doing one job, used by Function 13)
- `denoise` — blurs the image slightly to remove grainy noise
- `threshold_mask` — splits the image into "bright" and "dark" using Otsu's method (picks the cut-off automatically); flips the result if the background was marked as the object
- `color_mask` — keeps only pixels inside a colour range (HSV), for objects with a distinct colour
- `grabcut_mask` — given a box around the object, separates the object from the background around it
- `clean_mask` — removes leftover specks (opening) and fills small gaps (closing)
- `largest_object` — finds every blob in the mask (contours), throws away tiny ones, and keeps only the biggest; real holes inside the object are kept, so defects aren't hidden
- `_auto_mask` — runs threshold first to get a rough outline, then uses that outline's box for GrabCut to refine it; falls back to the rough outline if GrabCut fails
- `_best_video_frame` — for videos from a fixed camera: learns what the empty scene looks like (background subtraction) and returns the frame where the object is largest; the video should start without the object in it

**Function 13 — `clean_capture`** (the tool the AI agent can call)
- Checks the file exists and is a supported image or video
- Picks how to separate the object from the background based on `method`:
  - `"auto"` (default) — images: threshold + GrabCut; videos: background subtraction
  - `"threshold"` — object is much brighter or darker than the background
  - `"color"` — needs `hsv_lower` and `hsv_upper`
  - `"grabcut"` — needs `rect`, a box `[x, y, width, height]` around the object
  - `"background"` — videos only
- Crops to the object and makes the background transparent
- Saves the cut-out and the black-and-white mask into `temp/cleaned/`
- Returns a dictionary: where the files were saved, the method used, the object's box, its size in pixels, and what fraction of the image it takes up
- If something goes wrong, returns `ok: False` with a message saying what to try instead (instead of crashing), so the agent can read it and retry

**Function 14 — `main`**
- Opens the webcam (stops with an error if it can't)
- Asks the user to choose: (1) capture images, (2) record video, or (3) clean a saved file
- Runs the chosen function
- Always releases the webcam at the end

Only runs the menu if you execute this file directly (`python vision.py`), not if it's imported elsewhere

# Part 7 — The main agent (`main_code.py`)

`main_code.py` imports your own modules (`rag` and `vision`), wraps them as tools, and builds one main agent around them.

**Function 15 — `setup_langsmith`**
- Loads `.env`, turns on LangSmith tracing, and only asks for the API key if it isn't set yet

**RAG tool — `ask_study_docs`**
- Wraps the whole RAG agent from `rag.py` as **one tool**: question in, cited answer out
- `get_rag_agent` builds the RAG agent the first time it's needed ("lazy"), so the chat starts fast,
  then reuses it
- Searches every file already indexed in Chroma (run `python rag.py` to add files)

**Vision tools — `clean_capture_tool` and `take_photo`**
- `clean_capture_tool` wraps `clean_capture` from `vision.py` as a tool, using its docstring as the description
- `take_photo` opens the webcam, skips the first few dark frames, and saves one photo to `temp/captures/`

**Maths tools — `add`, `multiply`, `divide`**
- So the agent computes exact answers instead of guessing at arithmetic

`TOOLS` is the list of every tool above.

**The prompt — `SYSTEM_PROMPT`**
- Combines **Chain-of-Thought** and **ReAct** in one agent:
  - ReAct = the agent's loop: think → call a tool → read the result → repeat
  - CoT = the prompt makes the model write a `Thought:` before each tool call, and reason in numbered steps before its final `Answer:`
- Also says which tool to use for which kind of question

**Function 16 — `build_main_agent`**
- Creates the agent with the same Ollama model as `rag.py` (temperature 0.2), plus:
  - step limits so a confused model can't loop forever (8 model calls, 8 tool calls, 3 RAG calls per question)
  - a checkpointer that remembers the conversation while the program runs

**Function 17 — `show_steps`**
- Prints the tool calls from each turn, so you can watch the ReAct loop

**Function 18 — `main`** (runs when you execute `python main_code.py`)
1. Sets up LangSmith
2. Builds the main agent
3. Loops: asks for your message, runs the agent, prints the tool calls it made and its final answer
4. Uses the same `thread_id` every turn, so the agent remembers earlier messages; type `quit` to exit
