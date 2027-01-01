# Answer-quality evaluation

100 BioASQ test questions · hybrid retriever (BM25 + dense, RRF), top 5 passages · generator `ministral-3-3b-ctx8192` · RAGAS judge `ministral-3-3b-ctx8192` · RAGAS 0.4.4

## RAGAS (LLM-judged)

| Metric | Mean | Rows scored |
|---|---|---|
| faithfulness | 0.861 | 100 of 100 |
| answer_relevancy | 0.771 | 100 of 100 |
| context_precision | 0.763 | 100 of 100 |
| context_recall | 0.841 | 100 of 100 |

## No LLM needed

| Metric | Mean | What it compares |
|---|---|---|
| Retrieval precision@5 | 0.498 | share of the top 5 passages that are BioASQ gold |
| Retrieval recall@5 | 0.505 | share of the gold passages found in the top 5 |
| Retrieval hit@5 | 0.870 | at least one gold passage in the top 5 |
| Answer token F1 | 0.288 | word overlap with the BioASQ reference answer |
| Answer ROUGE-L | 0.216 | longest common word sequence with the reference |
