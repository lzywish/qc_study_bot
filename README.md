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
├── eval/               <- test set, eval script and saved runs (see Part 8)
└── temp/               <- photos taken by the agent and cleaned images
```

# How to run

1. Install Ollama and pull the models:
   `ollama pull gemma4:e2b` and `ollama pull nomic-embed-text`
   (`gemma4:26b` gives better answers but is 18 GB, so it needs more than an 8 GB GPU. See Known limitations)
2. Create the venv and install packages: `pip install -r requirements.txt`
3. Put your study files in `docs-rag-agent/`
4. Index them: `python rag.py`, then pick a file (or `a` for all).
   This also lets you chat with the RAG agent on its own.
5. Run the main agent: `python main_code.py`

Indexing is done once per file and saved in `data/chroma_db/`. Scanned PDFs are slow the first
time because every page goes through OCR (about 2 seconds per page).

`main_code.py` builds its keyword (BM25) index when it starts, so restart it after indexing new files.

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

# Part 2b — Keyword search (BM25) and fusion (`rag.py`)

Vector search finds chunks with a similar **meaning**. BM25 finds chunks that share the query's exact
**words**, which is better for specific terms (e.g. "Reynolds number", "Bernoulli") that embeddings can blur.
Hybrid retrieval runs both and merges the two rankings.

**Function 9a — `tokeniser_prep`**
- Lowercases the text and splits it into words with `re.findall(r"\w+", ...)`, dropping punctuation
- The same function is used on chunks and on queries, so their words match

**Function 9b — `build_bm25_index`**
- Tokenises every chunk and builds a `BM25Okapi` index (from `rank_bm25`)

**Function 9c — `bm25_search`**
- Scores every chunk against the query and returns the positions of the top n, best first
- Drops chunks with a score of 0 (no shared words), so they don't get votes in the fusion step

**Function 9d — `get_chunks`**
- Fetches every stored chunk (text, metadata and ID) from Chroma, optionally only from the chosen files

**Function 9e — `rrf`** (Reciprocal Rank Fusion)
- Merges several ranked lists of chunk IDs: each list adds `1 / (60 + rank)` to every chunk it contains
- A chunk found by both searches gets two votes and rises to the top
- Only ranks are used, not raw scores, so BM25 scores and Chroma distances don't need to be on the same scale

**Function 9f — `build_hybrid_retriever`**
- Builds the BM25 index **once** from the stored chunks (Functions 9d and 9b), plus `id_to_pos`,
  which maps each chunk ID back to its text and metadata
- Returns a `retrieve(query)` function that runs one hybrid search:
  - vector search: the `RETRIEVAL_CANDIDATES` (20) chunks closest in meaning to the query
  - keyword search: the 20 chunks with the highest BM25 score
  - merges both rankings with RRF (Function 9e) and keeps the best `RETRIEVAL_TOP_K` (4)
  - skips chunks added after the retriever was built (e.g. by running `rag.py` while `main_code.py` is open)
- Used by both the agent's search tool and the eval script, so they always search the same way

# Part 3 — RAG agent prompts and setup (`rag.py`)

Three instruction text blocks (plain multi-line strings, not code):
- `RAG_WORKFLOW_INSTRUCTIONS` — the RAG agent's workflow: plan, search first, delegate, synthesize, verify
- `CHUNK_ANALYST_INSTRUCTIONS` — the helper AI's instructions: read one chunk file, extract facts,
  summarize under 300 words, and allow for misread characters in OCR text
- `SUBAGENT_DELEGATION_INSTRUCTIONS` — how the RAG agent hands work to the helper (one file per call, up to N in parallel)

`MAX_CONCURRENT_ANALYSTS = 3` fills in the `{max_concurrent_analysts}` placeholder

# Part 4 — Building the RAG agent (`rag.py`)

**Function 10 — `build_agent`** (takes the vector store, and optionally the files to search)
- Optional settings: `temperature` (default `CHAT_TEMPERATURE` = 0.3) and `retrieval_log`, a list that
  records every search the agent makes (used by the eval script)
- If files are given, builds a Chroma filter so search only looks inside them
- Builds the hybrid retriever once (Function 9f)
- Creates a scratchpad "virtual filesystem" (`backend`) the agent can write to and read from

**Inner tool — `search_documents`** (defined inside `build_agent` so it can use the retriever,
the retrieval log and the backend: this is called a closure)
- Runs one hybrid search and gets the best 4 chunks
- If a `retrieval_log` was given, adds the query and each chunk's ID, page and full text to it
- Saves each one as `/retrieved/<batch_id>/chunk_N.md` with a header showing the source, page,
  and a warning if the text came from OCR
- Returns the list of saved file names

**Assembling everything**
- Glues the instruction blocks together, describes the `chunk-analyst` helper, connects to the
  Ollama chat model (temperature 0.3 by default, context window `NUM_CTX` = 8192 tokens) and calls `create_deep_agent(...)`
- `NUM_CTX` is set explicitly because the deep agent's built-in prompts take several thousand tokens,
  and Ollama's default context could cut them off

# Part 5 — Running `rag.py` directly

1. Lists the files and asks which one to study
2. Indexes them if needed (Part 1 + Part 2)
3. Builds the RAG agent, filtered to the chosen file(s)
4. Loops: asks for a question, runs the agent, prints its final answer, until you type `quit`

# Part 6 — Vision (`vision.py`): capturing and cleaning images

> **Not tested yet.** The vision code (and the `take_photo` and `clean_capture` tools that the main agent uses)
> has not been tested properly, unlike the RAG agent (see Part 8). Expect bugs.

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
- `divide` returns an error message for division by zero instead of crashing the chat loop

`TOOLS` is the list of every tool above.

**The prompt — `SYSTEM_PROMPT`**
- Combines **Chain-of-Thought** and **ReAct** in one agent:
  - ReAct = the agent's loop: think → call a tool → read the result → repeat
  - CoT = the model's built-in thinking runs before each tool call (see Function 16), and the prompt makes it
    reason in numbered steps before its final `Answer:`
- Also says which tool to use for which kind of question: **every technical question** goes to `ask_study_docs`,
  even if the model thinks it already knows the answer, and only everyday questions are answered directly

**Function 16 — `build_main_agent`**
- Creates the agent with the same Ollama model and context size as `rag.py` (temperature 0.2), plus:
  - `reasoning=True`, which turns on the model's built-in thinking and returns it separately from the reply
  - step limits so a confused model can't loop forever (8 model calls, 8 tool calls, 3 RAG calls per question)
  - a checkpointer that remembers the conversation while the program runs
- Why `reasoning=True`: the prompt used to ask for a written `Thought:` line before each tool call. In testing, the small
  model often wrote that line and then stopped without calling the tool (only 1 of 6 study questions reached
  `ask_study_docs`). With built-in thinking and the broader routing rule, 4 of 6 did (see Part 8).

**Function 17 — `show_steps`**
- Prints a short extract of the model's thinking and the tool calls from each turn, so you can watch the ReAct loop

**Function 18 — `main`** (runs when you execute `python main_code.py`)
1. Sets up LangSmith
2. Builds the main agent
3. Loops: asks for your message, runs the agent, prints the tool calls it made and its final answer
4. Uses the same `thread_id` every turn, so the agent remembers earlier messages; type `quit` to exit

# Part 8 — Evaluation (`eval/`)

The RAG agent was tested on the textbook **Fundamentals of Fluid Mechanics (7th edition)**
(`MA3006.pdf`, 796 pages, 3,418 chunks), using 18 test questions with expected answers and "gold" pages
(the PDF pages that hold the answer, counting from 1).

**Test set — `rag_test_set.json`**
- Each question has an `id`, the `question`, the `expected_answer`, the `gold_pdf_pages` and what it `tests`
- The questions cover different kinds of difficulty: definitions, table lookups, formulas, questions worded
  differently from the book, multi-step calculations, a topic the book doesn't cover, a false premise,
  a homework-problem trap and near-duplicate questions

**Eval script — `run_eval.py`**

```
python eval/run_eval.py                   all 18 questions (about 15 minutes)
python eval/run_eval.py --core            the core 6 (q01, q03, q07, q09, q10, q11)
python eval/run_eval.py --ids q01 q07     chosen questions
python eval/run_eval.py --retrieval-only  retrieval check only, takes seconds
```

- Runs the agent at temperature 0, so reruns can be compared
- Each run is saved in `eval/runs/<date_time>/`:
  - `config.json` — every setting that could change the results (model, chunk size, top-k, index version, git commit)
  - `results.jsonl` — one record per question: the answer, the full text and pages of every chunk the agent
    retrieved, the queries it searched with, both hit scores and the time taken
  - `summary.json` — hit rates and timings for the whole run
- If one question fails (e.g. Ollama crashes), the error is recorded and the run carries on
- `eval/runs/` is not committed to git, since `results.jsonl` contains text from the textbook

Two retrieval scores are recorded for each question. Both count as a hit if at least one retrieved page is a gold page:
- **Question search hit** — one hybrid search with the question exactly as written, so it only measures retrieval
- **Agent hit** — every chunk the agent retrieved across all of its searches (it can rewrite the question
  and search several times), so it measures what the answer was actually based on

**Results** (run on 18 Dec 2026: `gemma4:e2b`, temperature 0, hybrid search, top 4 chunks per search)

| Q | Topic | Gold pages | Question search hit | Agent hit | Searches | Seconds |
|---|---|---|---|---|---|---|
| 1 | Glycerin viscosity (table lookup) | 2 | No | No | 5 | 68 |
| 2 | Newtonian fluid (definition) | 39 | Yes | Yes | 4 | 29 |
| 3 | Bubbles in pumps (cavitation, different wording) | 48, 149 | Yes | Yes | 5 | 51 |
| 4 | Pipe Reynolds numbers | 427, 440 | Yes | Yes | 5 | 37 |
| 5 | Entrance length (formula) | 429 | Yes | Yes | 5 | 53 |
| 6 | Bernoulli equation assumptions | 134, 318 | Yes | Yes | 5 | 84 |
| 7 | Buckingham pi theorem | 373 | Yes | Yes | 4 | 34 |
| 8 | Standard atmosphere at sea level (table) | 73 | Yes | Yes | 5 | 72 |
| 9 | Seawater pressure at 100 m (table + equation) | 2, 68 | No | No | 3 | 58 |
| 10 | Lattice Boltzmann (not in the book) | — | — | — | 5 | 71 |
| 11 | False premise (Re = 1000) | 427 | Yes | Yes | 2 | 42 |
| 12 | Cavitation pressure for carbon tetrachloride (homework trap) | 2, 48 | No | No | 5 | 66 |
| 13 | Density of water (underspecified) | 2 | No | No | 1 | 33 |
| 14 | Eulerian vs Lagrangian descriptions | 184 | Yes | Yes | 5 | 54 |
| 15 | Moody chart and Colebrook formula | 453–455 | Yes | Yes | 5 | 52 |
| 16 | Siphon example (worked example) | 149, 150 | Yes | Yes | 5 | 56 |
| 17 | Who introduced the boundary layer | 51, 53 | Yes | Yes | 2 | 13 |
| 18 | Flat plate transition (near-duplicate of Q4) | 440 | Yes | Yes | 5 | 38 |

- **Retrieval hit rate: 13/17 (76%)** for both scores (Q10 has no gold page, so it is left out)
- About 51 seconds per question, 15 minutes in total, no errors
- **All four misses (Q1, Q9, Q12, Q13) need Table 1.6 on PDF page 2.** The table is extracted column by column,
  so no search can match a liquid's name to its values (see Known limitations). In Q12 the search returns
  homework Problem 1.114 (PDF page 62) instead, which uses almost the same wording but has no answer.
- Searching several times did not help the agent find the table either: its agent hits match the single search exactly
- Hybrid search scored the same as vector search alone (13/17), while BM25 alone scored 11/17. The exact-term
  questions where BM25 should help most (Q1, Q12) all depend on the broken table.

**Answer quality** (graded by hand on 8 questions, in an earlier run before the eval script existed)

| Q | Topic | Result | Cause of failure |
|---|---|---|---|
| 1 | Glycerin viscosity | Fail | Table text is garbled, so it read the wrong value |
| 2 | Newtonian fluid | Pass | — |
| 3 | Bubbles in pumps | Partial | Said the book doesn't explain a point that it does |
| 4 | Pipe Reynolds numbers | Pass | — |
| 7 | Buckingham pi theorem | Fail | `k − r` is missing from the extracted sentence, so the answer left it out |
| 9 | Seawater pressure at 100 m | Pass | — |
| 10 | Lattice Boltzmann | Pass | Correctly said the book doesn't cover it |
| 11 | False premise (Re = 1000) | Partial | Gave the right numbers but didn't reject the premise directly |

Q9 passed in this earlier run because one of the agent's searches happened to find Table 1.6 that time.
In the eval run above (temperature 0) none of its searches did, so it counts as a retrieval miss there.

So retrieval mostly works, and the outright failures come from PDF text extraction (Q1, Q7). The partial answers
come from how the small model phrases its answers (Q3, Q11).

An LLM-judge framework (Ragas) was looked at for scoring answers automatically, but was not used in this version.

**Main agent (`main_code.py`) — tool routing smoke test**

A quick check that the main agent picks the right tool (one prompt per tool, run from a script, not part of `eval/`):

| Prompt | Expected tool | Before | After `reasoning=True` + routing rule |
|---|---|---|---|
| 6 study questions (e.g. "State the Buckingham pi theorem.") | `ask_study_docs` | 1 of 6 | **4 of 6** |
| "What is 3.7 times 12.5?" | `multiply` | Pass (46.25) | Pass |
| "Now multiply that result by 2." (memory) | `multiply` | Pass (92.5) | Pass |
| "What is the capital of France?" | none | Pass | Pass |
| "What is 10 divided by 0?" | `divide` | **Crashed** the chat loop | Correct answer ("undefined"), no crash |
| Remove the background from a synthetic test image | `clean_capture` | Pass (exact bounding box) | Pass |

- Before the fix, the model often wrote `Thought: ask_study_docs ...` as text and stopped, or printed raw
  tool-call syntax, instead of calling the tool
- The two study questions that still miss are both "What is a Newtonian fluid?": the model treats it as general
  knowledge and answers from memory
- `take_photo` was not tested (it would turn on the webcam), and the vision test only used a simple synthetic image

# Known limitations

Found while testing on Fundamentals of Fluid Mechanics (7th edition) (MA3006.pdf, 3,418 chunks).

**PDF text extraction (`pypdf`)**
- **Tables come out column by column, not row by row.** A row's values end up separated from its label,
  often in a different chunk. For example, glycerin's dynamic viscosity (1.50 N·s/m² in Table 1.6) is stored
  in a list of numbers with no "Glycerin" next to it, so neither search can find it and the model cannot read it.
- **Maths symbols are broken.** This book draws symbols with special fonts, so the text contains glyph codes
  instead of symbols (`/H11005` for `=`, `/H11002` for `−`), brackets come out as the digits `1 … 2`,
  and Greek letters come out as Latin ones (`τ` → `t`, `μ` → `m`).
- **Inline formulas are pulled out of their sentences**, e.g. the Buckingham Pi theorem reads
  "reduced to a relationship among ___ independent dimensionless products", with `k − r` elsewhere.
- **Margin notes and figure labels** are mixed into the page text.
- Page numbers are **PDF page numbers**, which don't match the numbers printed in the book.

Tried: switching to PyMuPDF and translating each font's characters fixed the symbols and brackets,
but made chunks more fragmented and still did not fix the tables, so it was reverted.

**Retrieval**
- Homework problems share a lot of words with the topics they ask about, so they can outrank the
  explanation that actually answers the question.

**Model**
- `gemma4:26b` (18 GB) does not fit in an 8 GB GPU, so it mostly ran on the CPU, took 10-20 minutes per
  question and crashed Ollama. `gemma4:e2b` fits and is fast, but its answers are weaker
  (e.g. listing file paths instead of answering).
- In the main agent, `gemma4:e2b` still answers some study questions from memory instead of calling
  `ask_study_docs` (2 of 6 in testing, e.g. "What is a Newtonian fluid?"), so those answers have no sources and
  can differ from the book (e.g. it said laminar below Re 2000 instead of the book's 2100).

**Indexing**
- `is_indexed` only checks the file name and `INDEX_VERSION`, so an edited file is not re-indexed unless it is
  renamed or `INDEX_VERSION` is increased.
- Renamed, moved or deleted files leave their old chunks in the database.
- If indexing is stopped halfway, the file counts as indexed (one chunk with the current version is enough),
  so it stays half-indexed. Delete `data/chroma_db/` and index again to fix it.

**Vision**
- The vision code in `vision.py` and the main agent's `take_photo` and `clean_capture` tools have not been tested yet.
  Only the RAG agent has been evaluated (Part 8).

# Use of AI tools

- Anthropic (2026). *Claude Code* (Claude Opus 5.5) [AI coding assistant]. https://claude.com/claude-code
- Claude Code was used to explain concepts and guide the implementation (e.g. hybrid retrieval with BM25 and RRF),
  review and debug the code, write parts of it (e.g. the eval script), restyle the comments, and draft this README.
  All design choices and results were reviewed by me.
