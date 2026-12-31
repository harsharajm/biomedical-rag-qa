"""Step 1: download the BioASQ dataset and pick the test questions.

BioASQ is a biomedical question-answering benchmark. Experts wrote each
question and marked which PubMed abstracts ("passages") contain the answer.
Those marked passages are our "gold" labels, so we can measure retrieval
without labelling anything by hand.

Run:  python prepare_data.py
"""
import ast
import json
import ssl
import urllib.request
from pathlib import Path

import pandas as pd

BASE_URL = (
    "https://huggingface.co/datasets/rag-datasets/rag-mini-bioasq"
    "/resolve/refs%2Fconvert%2Fparquet"
)
DOWNLOADS = {
    "passages.parquet": f"{BASE_URL}/text-corpus/passages/0000.parquet",
    "questions.parquet": f"{BASE_URL}/question-answer-passages/test/0000.parquet",
}
DATA_DIR = Path("data")
N_TEST_QUESTIONS = 300  # enough for stable numbers, small enough to run in a minute
SEED = 42               # same sample every run, so results are reproducible


def download():
    DATA_DIR.mkdir(exist_ok=True)
    for name, url in DOWNLOADS.items():
        path = DATA_DIR / name
        if not path.exists():
            print(f"Downloading {name} ...")
            # certifi's certificates avoid SSL errors on some macOS Python builds.
            try:
                import certifi
                context = ssl.create_default_context(cafile=certifi.where())
            except ImportError:
                context = None
            with urllib.request.urlopen(url, context=context) as resp, open(path, "wb") as f:
                f.write(resp.read())


def main():
    download()

    # 1. Passages: the PubMed id is stored as the table index, so make it a column.
    #    About 12k passages are the literal text "nan" (broken rows): drop them.
    passages = pd.read_parquet(DATA_DIR / "passages.parquet").reset_index()
    text = passages["passage"].fillna("").str.strip()
    passages = passages[(text != "") & (text.str.lower() != "nan")]
    passages.to_parquet(DATA_DIR / "passages_clean.parquet", index=False)
    passage_ids = set(passages["id"])
    print(f"Passages: {len(passages):,}")

    # 2. Questions: keep only gold passages that exist in our corpus
    #    (this mini version of BioASQ doesn't include every abstract).
    questions = pd.read_parquet(DATA_DIR / "questions.parquet").reset_index()  # id is the index here too
    questions["gold_ids"] = questions["relevant_passage_ids"].apply(
        lambda s: [pid for pid in ast.literal_eval(s) if pid in passage_ids]
    )
    questions = questions[questions["gold_ids"].apply(len) > 0]
    print(f"Questions with at least one gold passage: {len(questions):,}")

    # 3. Random sample of test questions.
    test = questions.sample(n=N_TEST_QUESTIONS, random_state=SEED)
    with open(DATA_DIR / "test_questions.jsonl", "w", encoding="utf-8") as f:
        for row in test.itertuples():
            f.write(json.dumps({
                "id": int(row.id),
                "question": row.question,
                "answer": row.answer,
                "gold_ids": [int(pid) for pid in row.gold_ids],
            }) + "\n")
    print(f"Saved {len(test)} test questions to data/test_questions.jsonl")


if __name__ == "__main__":
    main()
