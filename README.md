# Biomedical Literature Q&A (RAG)

A question-answering assistant for biomedical researchers. Ask a question in plain English; it finds the most relevant abstracts among **28,001 PubMed abstracts** and has an LLM (via [OpenRouter](https://openrouter.ai)) write a short answer that **cites the abstracts it used**.

The project also **measures** three retrieval methods against expert-labelled answers, instead of just assuming one works.

## Why RAG here

A general LLM hasn't memorised 28,000 research abstracts, and when it doesn't know, it can invent a plausible-sounding answer. Retrieval-augmented generation (RAG) fixes that: first **retrieve** the relevant abstracts, then **generate** an answer only from them, with citations a researcher can check.

## Results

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
    R --> F[Merge with RRF, keep top 5] --> G[LLM via OpenRouter:<br/>answer with citations]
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

python prepare_data.py   # ~1 min: downloads ~25 MB
python build_index.py    # ~18 min on a laptop CPU, once
python evaluate.py       # ~2 min: prints the results table
```

To generate answers, copy `.env.example` to `.env` and add your [OpenRouter API key](https://openrouter.ai/keys). The default model is free; set `OPENROUTER_MODEL` to use another. Retrieval and evaluation work without a key.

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

Results go to `results/summary.md`, with every answer and score in `results/*.jsonl`. Set `JUDGE_MODEL` to judge with a different model than the one that answers.

## Next steps

- Try a biomedical embedding model (e.g. one trained on PubMed) to see if dense retrieval catches up with BM25.
- Add a cross-encoder re-ranker on the hybrid top 20.

## Data

[rag-mini-bioasq](https://huggingface.co/datasets/rag-datasets/rag-mini-bioasq) (CC BY 2.5), derived from the BioASQ Task 11b training set.
