"""Step 5: grade the generated answers with RAGAS, using a local Ollama model.

For each test question:
  1. retrieve the top-k passages with the hybrid retriever (BM25 + dense, RRF)
  2. generate an answer with an Ollama model (OLLAMA_MODEL)
  3. score it with an Ollama judge model (JUDGE_MODEL, defaults to OLLAMA_MODEL):
       faithfulness        claims in the answer supported by the passages / all claims
       answer_relevancy    how well questions rebuilt from the answer match the real question
       context_precision   are the passages that help the reference answer ranked high?
       context_recall      claims in the reference answer supported by the passages / all claims
  plus metrics that need no LLM: retrieval precision@k / recall@k / hit@k against the
  BioASQ gold passages, and token F1 / ROUGE-L of the answer against the reference.

Run:  OLLAMA_MODEL=ministral-3:14b python evaluate_answers.py --n 50
      (run_eval.sh does the whole setup and calls this for you)

Resumable: every answer and every score is appended to results/ as soon as it is
made, so rerunning the same command continues where it stopped.
"""
import argparse
import asyncio
import json
import math
import os
import platform
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("RAGAS_DO_NOT_TRACK", "true")      # no usage analytics
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")  # silences a HF warning

TEST_FILE = Path("data/test_questions.jsonl")
RESULTS = Path("results")
ANSWERS_FILE = RESULTS / "answers.jsonl"
SCORES_FILE = RESULTS / "ragas_scores.jsonl"
SUMMARY_FILE = RESULTS / "summary.md"
RUN_INFO_FILE = RESULTS / "run_info.json"
METRICS = ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]


# ---------------------------------------------------------------- helpers

def read_jsonl(path):
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def append_jsonl(path, row):
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def words(text):
    text = re.sub(r"\[\d+\]", " ", text)  # drop citation markers like [2]
    return re.findall(r"[a-z0-9]+", text.lower())


def token_f1(answer, reference):
    a, r = words(answer), words(reference)
    if not a or not r:
        return 0.0
    common = 0
    counts = {}
    for w in r:
        counts[w] = counts.get(w, 0) + 1
    for w in a:
        if counts.get(w, 0) > 0:
            common += 1
            counts[w] -= 1
    if common == 0:
        return 0.0
    p, rc = common / len(a), common / len(r)
    return 2 * p * rc / (p + rc)


def rouge_l(answer, reference):
    """ROUGE-L F1: based on the longest common subsequence of words."""
    a, r = words(answer), words(reference)
    if not a or not r:
        return 0.0
    prev = [0] * (len(r) + 1)
    for x in a:
        cur = [0] * (len(r) + 1)
        for j, y in enumerate(r, start=1):
            cur[j] = prev[j - 1] + 1 if x == y else max(prev[j], cur[j - 1])
        prev = cur
    lcs = prev[-1]
    if lcs == 0:
        return 0.0
    p, rc = lcs / len(a), lcs / len(r)
    return 2 * p * rc / (p + rc)


def mean(values):
    vals = [v for v in values if v is not None and not math.isnan(v)]
    return (sum(vals) / len(vals), len(vals)) if vals else (float("nan"), 0)


def fmt_time(seconds):
    m, s = divmod(int(seconds), 60)
    h, m = divmod(m, 60)
    return f"{h}h{m:02d}m" if h else f"{m}m{s:02d}s"


# ---------------------------------------------------------------- setup checks

def context_window(base_url, model):
    """num_ctx the Ollama model was created with, or None if it uses the server default."""
    import urllib.request

    url = base_url.rstrip("/").removesuffix("/v1") + "/api/show"
    req = urllib.request.Request(url, data=json.dumps({"model": model}).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            params = json.load(resp).get("parameters", "")
    except Exception:
        return None
    match = re.search(r"num_ctx\s+(\d+)", params)
    return int(match.group(1)) if match else None


def check_ollama(base_url, models):
    """Fail early, with a clear message, if Ollama is down or a model is missing."""
    import openai

    try:
        available = {m.id for m in openai.OpenAI(base_url=base_url, api_key="ollama").models.list()}
    except openai.APIConnectionError:
        sys.exit(f"Can't reach Ollama at {base_url}. Start it (open the Ollama app, or run: ollama serve).")
    for m in models:
        if m not in available and f"{m}:latest" not in available:
            sys.exit(f"Ollama has no model '{m}'. Run: ollama pull {m}\nAvailable: {sorted(available)}")
        # Ollama's default 4096-token window silently cuts the RAGAS prompts (5 passages + instructions).
        ctx = context_window(base_url, m)
        if ctx is None or ctx < 8192:
            print(f"WARNING: '{m}' has a {ctx or 'default (4096)'}-token context window, so long prompts get "
                  "truncated and scores become unreliable. run_eval.sh creates an 8192-token copy for you.")


# ---------------------------------------------------------------- stage 1: answers

def generate_answers(questions, k, model):
    import rag  # imported here so OLLAMA_MODEL is already set in the environment

    done = {row["id"] for row in read_jsonl(ANSWERS_FILE)}
    todo = [q for q in questions if q["id"] not in done]
    if not todo:
        print(f"Answers: all {len(questions)} already generated.")
        return
    print(f"Answers: {len(done)} done, generating {len(todo)} with {model} ...")
    retrievers, id_to_text = rag.load_retrievers()
    start = time.time()
    for n, q in enumerate(todo, start=1):
        ids = retrievers["hybrid"].search(q["question"], k=k)
        passages = [(pid, id_to_text[pid]) for pid in ids]
        t0 = time.time()
        answer = rag.generate_answer(q["question"], passages)
        append_jsonl(ANSWERS_FILE, {
            "id": q["id"],
            "question": q["question"],
            "reference": q["answer"],
            "gold_ids": q["gold_ids"],
            "context_ids": ids,
            "contexts": [text for _, text in passages],
            "answer": answer,
            "generator": model,
            "gen_seconds": round(time.time() - t0, 1),
        })
        eta = (time.time() - start) / n * (len(todo) - n)
        print(f"  answer {n}/{len(todo)}  ({time.time() - t0:.0f}s, ETA {fmt_time(eta)})", flush=True)


# ---------------------------------------------------------------- stage 2: RAGAS scores

def build_metrics(judge, base_url):
    import instructor
    from openai import AsyncOpenAI
    from ragas.embeddings.base import embedding_factory
    from ragas.llms import llm_factory
    from ragas.metrics.collections import (
        AnswerRelevancy,
        ContextPrecision,
        ContextRecall,
        Faithfulness,
    )

    from rag import EMBED_MODEL

    # JSON mode works with Ollama's OpenAI-compatible API. If a model keeps returning
    # unparseable output, try RAGAS_JSON_MODE=md_json.
    mode = {"json": instructor.Mode.JSON, "md_json": instructor.Mode.MD_JSON}[
        os.getenv("RAGAS_JSON_MODE", "json")
    ]
    client = AsyncOpenAI(base_url=base_url, api_key="ollama", timeout=900, max_retries=2)
    # Judge replies are short JSON; capping them leaves room in the context window for the prompt.
    llm = llm_factory(judge, client=client, mode=mode, temperature=0, max_tokens=2048)
    embeddings = embedding_factory("huggingface", EMBED_MODEL)
    return {
        "faithfulness": lambda r: Faithfulness(llm=llm).ascore(
            user_input=r["question"], response=r["answer"], retrieved_contexts=r["contexts"]),
        "answer_relevancy": lambda r: AnswerRelevancy(llm=llm, embeddings=embeddings).ascore(
            user_input=r["question"], response=r["answer"]),
        "context_precision": lambda r: ContextPrecision(llm=llm).ascore(
            user_input=r["question"], reference=r["reference"], retrieved_contexts=r["contexts"]),
        "context_recall": lambda r: ContextRecall(llm=llm).ascore(
            user_input=r["question"], retrieved_contexts=r["contexts"], reference=r["reference"]),
    }


async def score_answers(judge, base_url, wanted, attempts=2):
    answers = [r for r in read_jsonl(ANSWERS_FILE) if r["id"] in wanted]
    done = {row["id"] for row in read_jsonl(SCORES_FILE)}
    todo = [r for r in answers if r["id"] not in done]
    if not todo:
        print(f"Scores: all {len(answers)} already scored.")
        return
    print(f"Scores: {len(done)} done, scoring {len(todo)} with judge {judge} ...")
    metrics = build_metrics(judge, base_url)
    start = time.time()
    for n, row in enumerate(todo, start=1):
        t0 = time.time()
        out = {"id": row["id"], "judge": judge}
        for name, run in metrics.items():
            out[name], out[name + "_error"] = None, None
            for attempt in range(attempts):
                try:
                    value = float((await run(row)).value)
                    out[name] = None if math.isnan(value) else value
                    out[name + "_error"] = None if out[name] is not None else "judge returned no statements (NaN)"
                    break
                except Exception as e:  # a bad JSON reply from the judge, a timeout, ...
                    out[name + "_error"] = f"{type(e).__name__}: {str(e)[:300]}"
        out["score_seconds"] = round(time.time() - t0, 1)
        append_jsonl(SCORES_FILE, out)
        eta = (time.time() - start) / n * (len(todo) - n)
        shown = "  ".join(f"{m[:12]}={out[m]:.2f}" if out[m] is not None else f"{m[:12]}=fail" for m in METRICS)
        print(f"  scored {n}/{len(todo)}  {shown}  ({time.time() - t0:.0f}s, ETA {fmt_time(eta)})", flush=True)


# ---------------------------------------------------------------- stage 3: summary

def summarise(n, k, model, judge, started, wanted):
    import ragas

    answers = {r["id"]: r for r in read_jsonl(ANSWERS_FILE)}
    scores = {r["id"]: r for r in read_jsonl(SCORES_FILE)}
    ids = [i for i in answers if i in scores and i in wanted]

    rows = [answers[i] for i in ids]
    prec = [len(set(r["context_ids"]) & set(r["gold_ids"])) / k for r in rows]
    rec = [len(set(r["context_ids"]) & set(r["gold_ids"])) / len(r["gold_ids"]) for r in rows]
    hit = [float(bool(set(r["context_ids"]) & set(r["gold_ids"]))) for r in rows]
    f1 = [token_f1(r["answer"], r["reference"]) for r in rows]
    rl = [rouge_l(r["answer"], r["reference"]) for r in rows]

    lines = [
        f"# Answer-quality evaluation\n",
        f"{len(ids)} BioASQ test questions · hybrid retriever (BM25 + dense, RRF), top {k} passages · "
        f"generator `{model}` · RAGAS judge `{judge}` · RAGAS {ragas.__version__}\n",
        "## RAGAS (LLM-judged)\n",
        "| Metric | Mean | Rows scored |",
        "|---|---|---|",
    ]
    for m in METRICS:
        value, count = mean([scores[i][m] for i in ids])
        lines.append(f"| {m} | {value:.3f} | {count} of {len(ids)} |")
    lines += [
        "\n## No LLM needed\n",
        "| Metric | Mean | What it compares |",
        "|---|---|---|",
        f"| Retrieval precision@{k} | {mean(prec)[0]:.3f} | share of the top {k} passages that are BioASQ gold |",
        f"| Retrieval recall@{k} | {mean(rec)[0]:.3f} | share of the gold passages found in the top {k} |",
        f"| Retrieval hit@{k} | {mean(hit)[0]:.3f} | at least one gold passage in the top {k} |",
        f"| Answer token F1 | {mean(f1)[0]:.3f} | word overlap with the BioASQ reference answer |",
        f"| Answer ROUGE-L | {mean(rl)[0]:.3f} | longest common word sequence with the reference |",
    ]
    failed = {m: sum(scores[i][m] is None for i in ids) for m in METRICS}
    if any(failed.values()):
        lines.append(f"\nJudge failures (left out of the means): {failed}. Details: `*_error` fields in {SCORES_FILE}.")
    summary = "\n".join(lines) + "\n"
    SUMMARY_FILE.write_text(summary, encoding="utf-8")

    gen_s = sum(r.get("gen_seconds", 0) for r in rows)
    score_s = sum(scores[i].get("score_seconds", 0) for i in ids)
    RUN_INFO_FILE.write_text(json.dumps({
        "finished_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "questions_requested": n, "questions_scored": len(ids), "top_k": k,
        "generator_model": model, "judge_model": judge, "ragas_version": ragas.__version__,
        "python": platform.python_version(), "machine": f"{platform.system()} {platform.machine()}",
        "generation_seconds": round(gen_s), "scoring_seconds": round(score_s),
        "wall_seconds_this_run": round(time.time() - started),
    }, indent=2), encoding="utf-8")
    print("\n" + summary)
    print(f"Saved {SUMMARY_FILE}, {RUN_INFO_FILE}, {ANSWERS_FILE}, {SCORES_FILE}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--n", type=int, default=50, help="number of test questions (default 50)")
    parser.add_argument("--k", type=int, default=5, help="passages retrieved per question (default 5)")
    parser.add_argument("--fresh", action="store_true", help="delete earlier results and start over")
    parser.add_argument("--rescore", action="store_true",
                        help="keep the generated answers, delete the RAGAS scores and score again")
    args = parser.parse_args()

    model = os.getenv("OLLAMA_MODEL")
    if not model:
        sys.exit("Set OLLAMA_MODEL, e.g.  OLLAMA_MODEL=ministral-3:14b python evaluate_answers.py")
    judge = os.getenv("JUDGE_MODEL") or model
    base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1")
    started = time.time()

    RESULTS.mkdir(exist_ok=True)
    if args.fresh:
        for f in (ANSWERS_FILE, SCORES_FILE, SUMMARY_FILE, RUN_INFO_FILE):
            f.unlink(missing_ok=True)
    if args.rescore:
        SCORES_FILE.unlink(missing_ok=True)
    for f, label in ((ANSWERS_FILE, "generator"), (SCORES_FILE, "judge")):
        old = {r.get(label) for r in read_jsonl(f)} - {None}
        want = model if label == "generator" else judge
        if old and old != {want}:
            sys.exit(f"{f} was made with {old}, not {want}. Rerun with --fresh to start over.")

    check_ollama(base_url, {model, judge})
    questions = read_jsonl(TEST_FILE)[: args.n]
    if len(questions) < args.n:
        sys.exit(f"Only {len(questions)} questions in {TEST_FILE}. Run prepare_data.py first.")

    generate_answers(questions, args.k, model)
    wanted = {q["id"] for q in questions}
    asyncio.run(score_answers(judge, base_url, wanted))
    summarise(args.n, args.k, model, judge, started, wanted)


if __name__ == "__main__":
    main()
