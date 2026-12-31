"""Step 3: measure how often each retriever finds the expert-marked passages.

Metrics (higher is better):
  Hit@5      Did at least one gold passage make the top 5?
  P@5        What fraction of the top 5 are gold passages?
  R@5        What fraction of a question's gold passages made the top 5?
  Recall@10  What fraction of a question's gold passages made the top 10?
  MRR@10     How high was the first gold passage? (1/rank, 0 if not in top 10)
  ms/query   How long one search takes

Run:  python evaluate.py      (writes results.md)
"""
import json
import time

from rag import load_retrievers

TEST_FILE = "data/test_questions.jsonl"
K = 10


def score(retrieved, gold):
    """Return (hit@5, precision@5, recall@5, recall@10, reciprocal rank) for one question."""
    gold = set(gold)
    top5 = set(retrieved[:5])
    hit5 = bool(gold & top5)
    precision5 = len(gold & top5) / 5
    recall5 = len(gold & top5) / len(gold)
    recall10 = len(gold & set(retrieved[:K])) / len(gold)
    rr = next((1 / rank for rank, pid in enumerate(retrieved, start=1) if pid in gold), 0.0)
    return hit5, precision5, recall5, recall10, rr


def main():
    with open(TEST_FILE, encoding="utf-8") as f:
        questions = [json.loads(line) for line in f]

    print("Loading retrievers (BM25 index + embedding model) ...")
    retrievers, _ = load_retrievers()

    rows = []
    for retriever in retrievers.values():
        per_question = []
        start = time.time()
        for q in questions:
            retrieved = retriever.search(q["question"], k=K)
            per_question.append(score(retrieved, q["gold_ids"]))
        ms = (time.time() - start) / len(questions) * 1000
        means = [sum(col) / len(col) for col in zip(*per_question)]
        rows.append((retriever.name, *means, ms))
        print(f"  {retriever.name}: done")

    table = [
        f"Evaluated on {len(questions)} BioASQ questions.\n",
        "| Retriever | Hit@5 | P@5 | R@5 | Recall@10 | MRR@10 | ms/query |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, hit5, p5, r5, recall10, mrr, ms in rows:
        table.append(f"| {name} | {hit5:.3f} | {p5:.3f} | {r5:.3f} | {recall10:.3f} | {mrr:.3f} | {ms:.0f} |")

    output = "\n".join(table)
    print("\n" + output)
    with open("results.md", "w", encoding="utf-8") as f:
        f.write(output + "\n")
    print("\nSaved to results.md")


if __name__ == "__main__":
    main()
