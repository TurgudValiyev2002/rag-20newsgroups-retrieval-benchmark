# One-Page Report: 20 Newsgroups RAG Retrieval Benchmark

## Motivation

We evaluated retrieval methods because RAG depends on retrieving useful evidence before answer generation.

## Dataset and Method

The experiment used 2500 20 Newsgroups documents and 250 query documents. A hit means at least one retrieved document has the same newsgroup category as the query. We compared TF-IDF, BM25-style sparse retrieval, and LSA dense retrieval.

## Results

| method | hit_at_1 | hit_at_3 | hit_at_5 | mrr | mean_query_latency_ms |
| --- | --- | --- | --- | --- | --- |
| tfidf_cosine | 0.6600 | 0.8360 | 0.8840 | 0.7588 | 0.0147 |
| bm25_style | 0.6600 | 0.8360 | 0.8840 | 0.7588 | 0.0156 |
| lsa_128_dense | 0.6400 | 0.7960 | 0.8680 | 0.7315 | 0.0107 |

## Interpretation

TF-IDF and BM25-style retrieval were strongest with 0.8840 Hit@5. LSA was faster but less accurate. Sparse lexical evidence was better for this category-retrieval task.

## Conclusion

For this corpus, simple sparse retrieval is a strong RAG baseline. Dense compression needs careful tuning or stronger embeddings to beat it.
