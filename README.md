# 20 Newsgroups RAG Retrieval Benchmark

![Hit@5 comparison](results/hit_at_5_comparison.png)

## Motivation

Retrieval quality controls how useful a RAG system can be. If the retriever brings weak evidence, the final answer is likely to be weak even if the generator is strong.

## Dataset

We used the real 20 Newsgroups training corpus. After filtering short documents, the benchmark used 2500 gallery documents, 250 queries, and 20 categories.

## Methods

We compared TF-IDF cosine retrieval, a BM25-style sparse retrieval variant, and 128-dimensional LSA dense retrieval.

## Results

| method | hit_at_1 | hit_at_3 | hit_at_5 | mrr | mean_query_latency_ms |
| --- | --- | --- | --- | --- | --- |
| tfidf_cosine | 0.6600 | 0.8360 | 0.8840 | 0.7588 | 0.0147 |
| bm25_style | 0.6600 | 0.8360 | 0.8840 | 0.7588 | 0.0156 |
| lsa_128_dense | 0.6400 | 0.7960 | 0.8680 | 0.7315 | 0.0107 |

![Latency comparison](results/latency_comparison.png)

## Interpretation

TF-IDF and the BM25-style variant tied in this setup with 0.8840 Hit@5. LSA was slightly faster but weaker, which suggests that low-rank dense compression lost useful category-specific terms.

## Limitations

The relevance label is category match, not human relevance judgment. This is still useful for retrieval benchmarking, but a stronger RAG benchmark should include question-answer pairs and judged evidence.

## How To Run

```bash
pip install -r requirements.txt
python 1_rag_20newsgroups_retrieval_benchmark.py
```
