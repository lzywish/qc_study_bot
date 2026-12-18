# run_eval.py
# Runs the RAG agent on the questions in rag_test_set.json and saves one record per question,
# so the results can be scored by hand, with our own retrieval hit rate, or later with an eval framework (Ragas, DeepEval).
#
# Run from the qc_study_bot folder, with the venv active:
#   python eval/run_eval.py                    all 18 questions (slow, since the agent runs once per question)
#   python eval/run_eval.py --core             only the core 6 (q01, q03, q07, q09, q10, q11)
#   python eval/run_eval.py --ids q02 q07      only these questions
#   python eval/run_eval.py --retrieval-only   skip the agent and only check retrieval (takes seconds)
#
# Each run is saved in its own folder, eval/runs/<date_time>/:
#   config.json     the settings used, so runs can be compared (change one setting at a time between runs)
#   results.jsonl   one record (one line of JSON) per question
#   summary.json    hit rates and timings for the whole run
#
# Two retrieval scores are recorded for each question:
#   question_search_hit   one hybrid search with the question exactly as written. No LLM is involved, so it
#                         only measures retrieval, and it gives the same result every time.
#   agent_hit             every chunk the agent retrieved across all of its searches. The agent can rewrite the
#                         question and search several times, so this measures what the answer was actually based on.
# Both are True if at least one retrieved page is a gold page, and None for questions with no gold pages (q10).

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

# rag.py is in the parent folder, so that folder has to be added to the import path before importing it
PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR))

import rag # noqa: E402 (this import has to come after the sys.path line above)
from langchain.messages import HumanMessage # noqa: E402

TEST_SET = Path(__file__).parent / "rag_test_set.json"
RUNS_DIR = Path(__file__).parent / "runs"
CORE_IDS = ["q01", "q03", "q07", "q09", "q10", "q11"] # The 6 questions to rerun after every change
EVAL_TEMPERATURE = 0 # Most predictable output, so reruns can be compared


def git_version() -> str:
    """Return the current git commit, with "+uncommitted" added if there are changes that are not committed yet."""
    try:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=PROJECT_DIR,
                                capture_output=True, text=True).stdout.strip()
        changes = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=PROJECT_DIR,
                                 capture_output=True, text=True).stdout.strip()
        return (commit or "unknown") + ("+uncommitted" if changes else "")
    except OSError: # git is not installed
        return "unknown"


def hit(pages: list, gold_pages: list) -> bool | None:
    """True if any retrieved page is a gold page. None if the question has no gold pages (e.g. q10, not in the book)."""
    if not gold_pages:
        return None
    return any(page in gold_pages for page in pages)


def unique_chunks(retrieval_log: list[dict]) -> tuple[list, list, list]:
    """Combine every search the agent made into one list of chunks, without duplicates, in the order they were found."""
    seen, ids, pages, texts = set(), [], [], []
    for search in retrieval_log:
        for chunk_id, page, text in zip(search["chunk_ids"], search["pages"], search["texts"]):
            if chunk_id not in seen:
                seen.add(chunk_id)
                ids.append(chunk_id)
                pages.append(page)
                texts.append(text)
    return ids, pages, texts


def hit_rate(values: list) -> dict:
    """Count the hits, leaving out questions with no gold pages (None)."""
    scored = [v for v in values if v is not None]
    return {"hits": sum(scored), "scored": len(scored), "rate": round(sum(scored) / len(scored), 3) if scored else None}


def main():
    parser = argparse.ArgumentParser(description="Run the RAG agent on the test set and log the results.")
    parser.add_argument("--core", action="store_true", help="only run the core 6 questions")
    parser.add_argument("--ids", nargs="+", help="only run these question IDs, e.g. --ids q01 q07")
    parser.add_argument("--retrieval-only", action="store_true", help="skip the agent and only check retrieval")
    args = parser.parse_args()

    # Print µ, ², ° and so on correctly, since the Windows terminal does not use UTF-8 by default
    sys.stdout.reconfigure(encoding="utf-8")

    tests = json.loads(TEST_SET.read_text(encoding="utf-8"))
    if args.core:
        tests = [t for t in tests if t["id"] in CORE_IDS]
    if args.ids:
        unknown = set(args.ids) - {t["id"] for t in tests}
        if unknown:
            raise SystemExit(f"Unknown question IDs: {sorted(unknown)}")
        tests = [t for t in tests if t["id"] in args.ids]

    vector_store = rag.open_vector_store()
    # The same hybrid search the agent uses, for the question-only retrieval check
    retrieve = rag.build_hybrid_retriever(vector_store)
    # The agent adds every search it makes to this list, which is cleared before each question
    retrieval_log: list[dict] = []
    agent = None
    if not args.retrieval_only:
        agent = rag.build_agent(vector_store, temperature=EVAL_TEMPERATURE, retrieval_log=retrieval_log)

    # Each run gets its own folder named by date and time, so earlier runs are never overwritten
    run_dir = RUNS_DIR / datetime.now().strftime("%Y-%m-%d_%H%M%S")
    run_dir.mkdir(parents=True)

    # Record every setting that could change the results, so two runs can be compared fairly
    config = {
        "date": datetime.now().isoformat(timespec="seconds"),
        "git_version": git_version(),
        "questions": [t["id"] for t in tests],
        "retrieval_only": args.retrieval_only,
        "chat_model": rag.CHAT_MODEL,
        "temperature": EVAL_TEMPERATURE,
        "num_ctx": rag.NUM_CTX,
        "embedding_model": rag.EMBEDDING_MODEL,
        "chunk_size": rag.CHUNK_SIZE,
        "chunk_overlap": rag.CHUNK_OVERLAP,
        "index_version": rag.INDEX_VERSION,
        "chunks_in_index": len(vector_store.get(include=[])["ids"]),
        "retrieval": "hybrid (vector + BM25, fused with RRF)",
        "retrieval_candidates": rag.RETRIEVAL_CANDIDATES,
        "retrieval_top_k": rag.RETRIEVAL_TOP_K,
        "reranker": None,
    }
    (run_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(f"Saving results to {run_dir}\n")

    records = []
    with open(run_dir / "results.jsonl", "w", encoding="utf-8") as results_file:
        for number, test in enumerate(tests, start=1):
            print(f"[{number}/{len(tests)}] {test['id']}: {test['question']}", flush=True)
            gold = test["gold_pdf_pages"]

            # 1. Retrieval only: one hybrid search with the question exactly as written
            question_pages = [doc.metadata.get("page") for doc in retrieve(test["question"])]

            # Field names follow what most eval frameworks expect: question, answer, contexts, ground_truth
            record = {
                "id": test["id"],
                "question": test["question"],
                "answer": None,
                "contexts": [], # Full text of every chunk the agent retrieved
                "context_pages": [],
                "context_ids": [],
                "search_queries": [], # The queries the agent actually searched with
                "ground_truth": test["expected_answer"],
                "gold_pages": gold,
                "tests": test["tests"],
                "question_search_pages": question_pages,
                "question_search_hit": hit(question_pages, gold),
                "agent_hit": None,
                "seconds": None,
                "error": None,
            }

            # 2. The full agent: search, chunk analysts, final answer
            if agent is not None:
                retrieval_log.clear() # Only keep this question's searches
                start = time.time()
                try:
                    result = agent.invoke({"messages": [HumanMessage(content=test["question"])]})
                    record["answer"] = result["messages"][-1].text
                except Exception as e: # e.g. Ollama crashed: record the error and carry on with the next question
                    record["error"] = f"{type(e).__name__}: {e}"[:500]
                record["seconds"] = round(time.time() - start, 1)

                ids, pages, texts = unique_chunks(retrieval_log)
                record.update(
                    contexts=texts,
                    context_pages=pages,
                    context_ids=ids,
                    search_queries=[search["query"] for search in retrieval_log],
                    agent_hit=hit(pages, gold),
                )

            # Write each record straight away, so the results so far are kept even if the run is stopped halfway
            results_file.write(json.dumps(record, ensure_ascii=False) + "\n")
            results_file.flush()
            records.append(record)

            status = f"    question search hit: {record['question_search_hit']}"
            if agent is not None:
                status += (f" | agent hit: {record['agent_hit']} | searches: {len(record['search_queries'])}"
                           f" | {record['seconds']}s" + (f" | ERROR: {record['error'][:80]}" if record["error"] else ""))
            print(status, flush=True)

    # Summary of the whole run
    summary = {"questions": len(records), "question_search_hit_rate": hit_rate([r["question_search_hit"] for r in records])}
    if agent is not None:
        timed = [r["seconds"] for r in records if r["seconds"] is not None]
        summary.update(
            agent_hit_rate=hit_rate([r["agent_hit"] for r in records]),
            errors=[r["id"] for r in records if r["error"]],
            total_seconds=round(sum(timed), 1),
            average_seconds=round(sum(timed) / len(timed), 1) if timed else None,
        )
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\nSummary:\n" + json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
