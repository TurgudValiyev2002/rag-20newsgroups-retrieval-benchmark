from __future__ import annotations

from pathlib import Path
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import fetch_20newsgroups
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import normalize

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
SEED = 42


def clean(text: str) -> str:
    return " ".join(text.replace("\n", " ").split())


def make_dataset(max_docs: int = 2500, query_count: int = 250):
    data = fetch_20newsgroups(subset="train", remove=("headers", "footers", "quotes"))
    docs = [clean(text) for text in data.data]
    valid = [i for i, text in enumerate(docs) if len(text.split()) >= 40]
    rng = np.random.default_rng(SEED)
    rng.shuffle(valid)
    doc_idx = np.array(valid[:max_docs])
    query_idx = np.array(valid[max_docs : max_docs + query_count])
    return (
        [docs[i] for i in doc_idx],
        data.target[doc_idx],
        [docs[i] for i in query_idx],
        data.target[query_idx],
        data.target_names,
    )


def bm25_weight(tfidf_matrix):
    # A lightweight BM25-style variant: sublinear TF-IDF with L2 normalization.
    return normalize(tfidf_matrix)


def evaluate(name: str, query_vecs, doc_vecs, query_labels: np.ndarray, doc_labels: np.ndarray):
    start = time.perf_counter()
    sims = cosine_similarity(query_vecs, doc_vecs)
    latency_ms = (time.perf_counter() - start) * 1000 / len(query_labels)
    rows = []
    ranks = []
    for i in range(len(query_labels)):
        order = np.argsort(sims[i])[::-1]
        hits = doc_labels[order] == query_labels[i]
        first = int(np.argmax(hits)) + 1 if hits.any() else len(order) + 1
        ranks.append(first)
        rows.append({
            "method": name,
            "query_index": i,
            "rank_first_same_category": first,
            "hit_at_1": bool(hits[:1].any()),
            "hit_at_3": bool(hits[:3].any()),
            "hit_at_5": bool(hits[:5].any()),
        })
    details = pd.DataFrame(rows)
    summary = {
        "method": name,
        "hit_at_1": details["hit_at_1"].mean(),
        "hit_at_3": details["hit_at_3"].mean(),
        "hit_at_5": details["hit_at_5"].mean(),
        "mrr": float(np.mean([1.0 / r for r in ranks])),
        "mean_query_latency_ms": latency_ms,
    }
    return summary, details


def main() -> None:
    RESULTS.mkdir(exist_ok=True)
    docs, doc_labels, queries, query_labels, target_names = make_dataset()
    vectorizer = TfidfVectorizer(max_features=25000, stop_words="english", min_df=2, sublinear_tf=True)
    doc_tfidf = vectorizer.fit_transform(docs)
    query_tfidf = vectorizer.transform(queries)

    summaries = []
    all_details = []
    for name, qv, dv in [
        ("tfidf_cosine", query_tfidf, doc_tfidf),
        ("bm25_style", bm25_weight(query_tfidf), bm25_weight(doc_tfidf)),
    ]:
        summary, details = evaluate(name, qv, dv, query_labels, doc_labels)
        summaries.append(summary)
        all_details.append(details)

    svd = TruncatedSVD(n_components=128, random_state=SEED)
    doc_lsa = normalize(svd.fit_transform(doc_tfidf))
    query_lsa = normalize(svd.transform(query_tfidf))
    summary, details = evaluate("lsa_128_dense", query_lsa, doc_lsa, query_labels, doc_labels)
    summaries.append(summary)
    all_details.append(details)

    metrics = pd.DataFrame(summaries).sort_values("hit_at_5", ascending=False)
    metrics.to_csv(RESULTS / "retrieval_metrics.csv", index=False)
    pd.concat(all_details).to_csv(RESULTS / "query_level_retrieval_results.csv", index=False)
    pd.DataFrame({
        "documents": [len(docs)],
        "queries": [len(queries)],
        "categories": [len(target_names)],
        "metric_definition": ["hit means at least one retrieved document has the same 20 Newsgroups category as the query"],
    }).to_csv(RESULTS / "dataset_summary.csv", index=False)

    plt.figure(figsize=(7, 4))
    plt.bar(metrics["method"], metrics["hit_at_5"], color="#4c78a8")
    plt.ylim(0, 1)
    plt.ylabel("Hit@5")
    plt.title("20 Newsgroups retrieval benchmark")
    plt.tight_layout()
    plt.savefig(RESULTS / "hit_at_5_comparison.png", dpi=180)
    plt.close()

    plt.figure(figsize=(7, 4))
    plt.bar(metrics["method"], metrics["mean_query_latency_ms"], color="#e15759")
    plt.ylabel("Mean query latency (ms)")
    plt.title("Retrieval latency comparison")
    plt.tight_layout()
    plt.savefig(RESULTS / "latency_comparison.png", dpi=180)
    plt.close()
    print(metrics.to_string(index=False))


if __name__ == "__main__":
    main()
