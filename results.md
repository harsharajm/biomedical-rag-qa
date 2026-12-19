Evaluated on 300 BioASQ questions.

| Retriever | Hit@5 | Recall@10 | MRR@10 | ms/query |
|---|---|---|---|---|
| BM25 (keyword) | 0.880 | 0.653 | 0.773 | 122 |
| Dense (embeddings) | 0.797 | 0.537 | 0.672 | 13 |
| Hybrid (BM25 + dense, RRF) | 0.900 | 0.679 | 0.789 | 142 |
