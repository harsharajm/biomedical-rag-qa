Evaluated on 300 BioASQ questions.

| Retriever | Hit@5 | P@5 | R@5 | Recall@10 | MRR@10 | ms/query |
|---|---|---|---|---|---|---|
| BM25 (keyword) | 0.880 | 0.474 | 0.522 | 0.653 | 0.773 | 150 |
| Dense (embeddings) | 0.797 | 0.379 | 0.421 | 0.537 | 0.672 | 18 |
| Hybrid (BM25 + dense, RRF) | 0.900 | 0.487 | 0.541 | 0.679 | 0.789 | 171 |
