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


# Part 3 — Agent prompts and setup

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

# Part 6 — Vision (`vision.py`): capturing and cleaning images

Define variables (IMAGE_EXTS, VIDEO_EXTS) — the file types the cleaner accepts

**Function 6 — `capture_images`**
- Grabs a set number of frames (default 10) from the webcam
- Skips any frame that fails to capture
- Saves each good frame as a PNG (`opencv0.png`, `opencv1.png`, ...)
- Prints how many images were actually saved

**Function 7 — `record_video`**
- Reads the webcam's width and height so the video file matches the frames
- Opens a video writer (`.mp4`) — stops early if it can't be opened
- Records frame by frame and shows a live preview window until you press `q`
- Wrapped in try/finally so the video file and window are always closed properly, even if something crashes

**Cleanup step functions** (small pieces, each doing one job, used by Function 8)
- `denoise` — blurs the image slightly to remove grainy noise
- `threshold_mask` — splits the image into "bright" and "dark" using Otsu's method (picks the cut-off automatically); flips the result if the background was marked as the object
- `color_mask` — keeps only pixels inside a colour range (HSV), for objects with a distinct colour
- `grabcut_mask` — given a box around the object, separates the object from the background around it
- `clean_mask` — removes leftover specks (opening) and fills small gaps (closing)
- `largest_object` — finds every blob in the mask (contours), throws away tiny ones, and keeps only the biggest; real holes inside the object are kept, so defects aren't hidden
- `_auto_mask` — runs threshold first to get a rough outline, then uses that outline's box for GrabCut to refine it; falls back to the rough outline if GrabCut fails
- `_best_video_frame` — for videos from a fixed camera: learns what the empty scene looks like (background subtraction) and returns the frame where the object is largest; the video should start without the object in it

**Function 8 — `clean_capture`** (the tool the AI agent can call)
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

**Function 9 — `main`**
- Opens the webcam (stops with an error if it can't)
- Asks the user to choose: (1) capture images, (2) record video, or (3) clean a saved file
- Runs the chosen function
- Always releases the webcam at the end

**Connecting to the agent**
- `main_code.py` imports `clean_capture` and puts it in the agent's tool list (`tools = [clean_capture]`)
- The agent reads the function's description to decide when to call it and what to pass in

Only runs the menu if you execute this file directly (`python vision.py`), not if it's imported elsewhere
