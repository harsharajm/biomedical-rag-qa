# Biomedical Literature Q&A (RAG)

A question-answering assistant for biomedical researchers. Ask a question in plain English; it finds the most relevant abstracts among **28,001 PubMed abstracts** and has an LLM (a local [Ollama](https://ollama.com) model or one via [OpenRouter](https://openrouter.ai)) write a short answer that **cites the abstracts it used**.

The project also **measures** both halves instead of assuming they work: three retrieval methods against expert-labelled abstracts, and the generated answers with [RAGAS](https://docs.ragas.io).

## Results at a glance

| What | Metric | Score |
|---|---|---|
| Retrieval (hybrid, 300 questions) | Hit@5 / MRR@10 | **0.900** / **0.789** |
| Retrieval (hybrid, 300 questions) | Precision@5 / Recall@5 | 0.487 / 0.541 |
| Answers (RAGAS, 100 questions) | Faithfulness | **0.861** |
| Answers (RAGAS, 100 questions) | Context recall | **0.841** |
| Answers (RAGAS, 100 questions) | Answer relevancy | 0.771 |
| Answers (RAGAS, 100 questions) | Context precision | 0.763 |

Answers were written and judged by Ministral 3 3B running locally; details and caveats [below](#answer-quality-ragas).

## Why RAG here

A general LLM hasn't memorised 28,000 research abstracts, and when it doesn't know, it can invent a plausible-sounding answer. Retrieval-augmented generation (RAG) fixes that: first **retrieve** the relevant abstracts, then **generate** an answer only from them, with citations a researcher can check.

## Retrieval results

300 test questions from [BioASQ](http://bioasq.org/), a biomedical QA benchmark where experts marked which abstracts answer each question (6.6 marked abstracts per question on average).

| Retriever | Hit@5 | P@5 | R@5 | Recall@10 | MRR@10 | ms/query |
|---|---|---|---|---|---|---|
| BM25 (keyword) | 0.880 | 0.474 | 0.522 | 0.653 | 0.773 | 150 |
| Dense (embeddings) | 0.797 | 0.379 | 0.421 | 0.537 | 0.672 | 18 |
| **Hybrid (BM25 + dense, RRF)** | **0.900** | **0.487** | **0.541** | **0.679** | **0.789** | 171 |

- **Hit@5**: did at least one expert-marked abstract make the top 5?
- **P@5 / R@5**: what fraction of the top 5 is expert-marked / what fraction of the expert-marked abstracts made the top 5?
- **Recall@10**: what fraction of the expert-marked abstracts made the top 10?
- **MRR@10**: how high was the first correct abstract? (1 = always first)

**What I found**

1. **Keyword search beat the embedding model.** Biomedical questions hinge on exact terms (gene names like *RET* or *EGFR*, drug names) that a general-purpose embedding model trained on everyday text doesn't represent well. BM25 matches them exactly.
2. **Hybrid was best on every quality metric.** Merging both rankings with Reciprocal Rank Fusion lifted Hit@5 from 0.797 (dense alone) to 0.900, because each method catches abstracts the other misses.
3. **The cost is speed.** Hybrid runs both searches, so it's ~11x slower than dense alone, but still well under a second.
4. **Precision@5 has a ceiling below 1.** Many questions have fewer than 5 expert-marked abstracts, so even a perfect ranker can't fill all 5 slots with them (on the 100-question answer set the ceiling is 0.708; hybrid reaches 0.498, about 70% of it).

## Answer quality (RAGAS)

The first 100 test questions, hybrid top-5 retrieval, answers generated and judged by **Ministral 3 3B** (`ministral-3:3b` in Ollama, context raised to 8,192 tokens), RAGAS 0.4.4. All 100 rows scored on every metric, no judge failures. Run time on a laptop (i5-11400H, RTX 3050 4 GB): 25 min to generate, 5 h 6 min to score.

| Metric | Mean | 95% CI | Perfect (1.0) | Zero | What it measures |
|---|---|---|---|---|---|
| Faithfulness | **0.861** | ±0.045 | 64 | 2 | Share of the answer's claims supported by the retrieved abstracts |
| Context recall | **0.841** | ±0.060 | 70 | 9 | Share of the reference answer's claims found in the retrieved abstracts |
| Answer relevancy | 0.771 | ±0.038 | 0 | 3 | How directly the answer addresses the question (embedding similarity) |
| Context precision | 0.763 | ±0.063 | 48 | 9 | Whether the useful abstracts are ranked at the top |

Metrics that need no LLM, on the same 100 questions:

| Metric | Mean | What it compares |
|---|---|---|
| Retrieval hit@5 | 0.870 | At least one expert-marked abstract in the top 5 |
| Retrieval precision@5 | 0.498 | Share of the top 5 that is expert-marked |
| Retrieval recall@5 | 0.505 | Share of the expert-marked abstracts in the top 5 |
| Answer token F1 | 0.288 | Word overlap with the BioASQ reference answer |
| Answer ROUGE-L | 0.216 | Longest common word sequence with the reference answer |

**How to read these**

1. **Faithfulness 0.86 is decent, not enough for medicine.** About 1 claim in 7 isn't backed by the retrieved abstracts; a biomedical tool should aim above 0.9.
2. **The RAGAS scores are probably optimistic.** The same small model wrote and judged the answers, and small self-judges tend to be lenient. The retrieval numbers need no LLM and are the most trustworthy.
3. **Token F1 and ROUGE-L are low by design.** The model paraphrases, and these metrics only count shared words, so they understate correct answers.
4. **Some zeros come from the references.** A few BioASQ reference answers describe a study's aim rather than answer the question, which drags context recall and precision down.
5. **Differences under ~0.05 are noise** at 100 questions (see the CI column).

Every answer, its retrieved abstracts and its scores are in [`results/`](results/): [`summary.md`](results/summary.md), `answers.jsonl`, `ragas_scores.jsonl`, `run_info.json` and the run log `eval.log`.

## How it works

```mermaid
flowchart LR
  subgraph Offline["Offline: run once"]
    A[28k PubMed abstracts] --> B[Embed each abstract<br/>MiniLM] --> C[(index/embeddings.npy)]
    A --> D[(BM25 keyword index)]
  end
  subgraph Online["Online: every question"]
    Q[Question] --> R[BM25 top 50 + dense top 50]
    C --> R
    D --> R
    R --> F[Merge with RRF, keep top 5] --> G[LLM via Ollama or OpenRouter:<br/>answer with citations]
  end
```

| File | What it does |
|---|---|
| `prepare_data.py` | Downloads BioASQ, removes broken rows, picks 300 test questions |
| `build_index.py` | Embeds every abstract once and saves the vectors (the slow, offline step) |
| `rag.py` | The pipeline: three retrievers + the answer-generation call. Everything else imports this |
| `evaluate.py` | Scores each retriever on the test questions and writes `results.md` |
| `evaluate_answers.py` | Generates answers with a local Ollama model and grades them with RAGAS; writes `results/` |
| `run_eval.sh` | One command for the whole answer evaluation on macOS/Linux |
| `results/` | The RAGAS run: every answer, its retrieved abstracts, all scores and the run log |
| `data/`, `index/` | Cleaned passages, test questions and pre-computed embeddings, so retrieval works right after cloning |
| `ask.py` | Ask one question from the command line |
| `app.py` | Streamlit web demo |

## Run it

Needs Python 3.10–3.14. Keep the project in a short folder path (e.g. `C:\projects\biomed-rag`): on Windows, very long paths break some libraries.

```powershell
git clone https://github.com/harsharajm/biomedical-rag-qa.git
cd biomedical-rag-qa
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt

python evaluate.py       # ~2 min: prints the results table
```

The retriever ships ready to use: the cleaned passages (`data/passages_clean.parquet`), the 300 test questions (`data/test_questions.jsonl`) and the pre-computed MiniLM embeddings (`index/embeddings.npy`) are in the repo. The BM25 index is rebuilt in memory at startup, and the embedding model downloads itself on first use. To rebuild everything from scratch:

```powershell
python prepare_data.py   # ~1 min: downloads ~25 MB
python build_index.py    # ~18 min on a laptop CPU, once
```

To generate answers, either run a local model with [Ollama](https://ollama.com) (set `OLLAMA_MODEL`, e.g. `ministral-3:3b`) or copy `.env.example` to `.env` and add your [OpenRouter API key](https://openrouter.ai/keys). Retrieval and evaluation work without either.

```powershell
python ask.py "Is the protein Papilin secreted?"
python ask.py "Is the protein Papilin secreted?" --no-llm   # retrieval only
streamlit run app.py
```

## Evaluate the answers (RAGAS + Ollama)

Grades generated answers on 50 test questions with four [RAGAS](https://docs.ragas.io) metrics: faithfulness, answer relevancy, context precision and context recall. A local [Ollama](https://ollama.com) model both writes the answers and judges them, so no API key is needed. It also reports retrieval precision/recall against the gold abstracts, and token F1 / ROUGE-L against the reference answers.

On a Mac (Apple Silicon, 16 GB+ for a 14B model) with [uv](https://docs.astral.sh/uv/) and Ollama installed and running:

```bash
OLLAMA_MODEL=ministral-3:14b ./run_eval.sh --n 2   # smoke test, a few minutes
OLLAMA_MODEL=ministral-3:14b ./run_eval.sh         # 50 questions, a few hours; resumes if stopped
```

Results go to `results/summary.md`, with every answer and score in `results/*.jsonl`. Set `JUDGE_MODEL` to judge with a different model than the one that answers; `--rescore` re-judges existing answers without regenerating them.

On Windows, with Ollama running and the `.venv` from above plus `pip install -r requirements-eval.in` (`requirements-eval.txt` is the macOS lock file):

```powershell
$env:OLLAMA_MODEL = "ministral-3:3b"
python evaluate_answers.py --n 100
```

For prompts this long, give the Ollama model at least 8,192 tokens of context (a Modelfile with `PARAMETER num_ctx 8192`); `run_eval.sh` does this automatically.

## Next steps

- Re-judge the same answers with a larger model (`JUDGE_MODEL`, `--rescore`) to check how lenient the 3B self-judge was.
- Score answers generated without retrieval, to show how much RAG adds to faithfulness.
- Add a cross-encoder re-ranker on the hybrid top 20, aimed at the low Recall@5.
- Try a biomedical embedding model (e.g. one trained on PubMed) to see if dense retrieval catches up with BM25.

## Data

[rag-mini-bioasq](https://huggingface.co/datasets/rag-datasets/rag-mini-bioasq) (CC BY 2.5), derived from the BioASQ Task 11b training set.
