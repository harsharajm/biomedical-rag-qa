"""Step 3: measure how often each retriever finds the expert-marked passages.

Metrics (higher is better):
  Hit@5      Did at least one gold passage make the top 5?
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
    """Return (hit@5, recall@10, reciprocal rank) for one question."""
    gold = set(gold)
    hit5 = any(pid in gold for pid in retrieved[:5])
    recall10 = len(gold & set(retrieved[:K])) / len(gold)
    rr = next((1 / rank for rank, pid in enumerate(retrieved, start=1) if pid in gold), 0.0)
    return hit5, recall10, rr


def main():
    with open(TEST_FILE, encoding="utf-8") as f:
        questions = [json.loads(line) for line in f]

    print("Loading retrievers (BM25 index + embedding model) ...")
    retrievers, _ = load_retrievers()

    rows = []
    for retriever in retrievers.values():
        hits, recalls, rrs = [], [], []
        start = time.time()
        for q in questions:
            retrieved = retriever.search(q["question"], k=K)
            hit5, recall10, rr = score(retrieved, q["gold_ids"])
            hits.append(hit5)
            recalls.append(recall10)
            rrs.append(rr)
        ms = (time.time() - start) / len(questions) * 1000
        n = len(questions)
        rows.append((retriever.name, sum(hits) / n, sum(recalls) / n, sum(rrs) / n, ms))
        print(f"  {retriever.name}: done")

    table = [
        f"Evaluated on {len(questions)} BioASQ questions.\n",
        "| Retriever | Hit@5 | Recall@10 | MRR@10 | ms/query |",
        "|---|---|---|---|---|",
    ]
    for name, hit5, recall10, mrr, ms in rows:
        table.append(f"| {name} | {hit5:.3f} | {recall10:.3f} | {mrr:.3f} | {ms:.0f} |")

    output = "\n".join(table)
    print("\n" + output)
    with open("results.md", "w", encoding="utf-8") as f:
        f.write(output + "\n")
    print("\nSaved to results.md")


if __name__ == "__main__":
    main()
