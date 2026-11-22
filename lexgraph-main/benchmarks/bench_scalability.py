"""Benchmark 1: query time vs corpus size -- custom index vs a pre-tokenised linear scan.

The corpus is shuffled once with a fixed seed and the benchmark then takes nested
prefixes of that order.  (The loader sorts by newsgroup, so the first 1,000 posts
of the unshuffled corpus are 99.5% ``alt.atheism`` and most query terms barely
occur in them.)  For each size, up to the corpus length plus the full corpus, the
same five queries are timed twice:

* **custom** -- hash-table lookup, BM25 over the query's postings, heap top-K;
* **naive** -- a linear scan over *pre-tokenised* documents: every document's
  term counts are built once, outside the timed region, and each query walks all
  of them to count document frequencies and score the matches with the same BM25
  formula and a full sort.

The naive scan used to re-tokenise every document on every query, which charged
the scan for work an index builder pays once and inflated the speedup to
thousands of times.  Pre-tokenising gives the honest question -- what does the
*index structure* save over scanning prepared data -- and the benchmark also
checks that both methods return the same top 10.
"""

from __future__ import annotations

import math
from typing import Dict, List, Sequence, Tuple

from benchmarks.common import (
    PALETTE,
    figure_path,
    matplotlib_backend,
    shuffled_corpus,
    style_axes,
    time_call,
    write_csv,
    write_markdown_table,
)
from config import BENCH_REPEATS, BENCH_SEED, BM25_B, BM25_K1
from core.bm25 import BM25
from core.inverted_index import InvertedIndex
from core.tokenizer import Tokenizer

#: Standard comparison sizes; the complete loaded corpus is always appended.
SIZES: Tuple[int, ...] = (1000, 2000, 5000, 10000, 15000)

#: Queries held fixed across sizes so the comparison is like-for-like.
QUERIES: Tuple[str, ...] = (
    "hockey playoffs goalie",
    "graphics texture rendering",
    "space shuttle orbit nasa",
    "government tax policy",
    "religion faith church",
)

#: One ``term -> frequency`` table per document.
TermCounts = List[Dict[str, int]]


def tokenize_corpus(
    texts: Sequence[str], tokenizer: Tokenizer
) -> Tuple[TermCounts, List[int]]:
    """Tokenise every document once, as the naive scan's preparation step.

    Args:
        texts: Raw document texts.
        tokenizer: Shared tokenizer.

    Returns:
        ``(counts, lengths)``: per-document term frequencies and token counts.

    Complexity:
        Time O(total tokens); space O(total unique terms per document).
    """
    counts: TermCounts = []
    lengths: List[int] = []
    for text in texts:
        tokens = tokenizer.tokenize(text)
        table: Dict[str, int] = {}
        for token in tokens:
            table[token] = table.get(token, 0) + 1
        counts.append(table)
        lengths.append(len(tokens))
    return counts, lengths


def naive_search(
    counts: TermCounts,
    lengths: Sequence[int],
    query: str,
    tokenizer: Tokenizer,
    k: int = 10,
) -> List[Tuple[float, int]]:
    """Linear scan over pre-tokenised documents: no index, no re-tokenising.

    Args:
        counts: Per-document term frequencies from :func:`tokenize_corpus`.
        lengths: Per-document token counts.
        query: Raw query.
        tokenizer: Shared tokenizer (used for the query only).
        k: Number of results.

    Returns:
        ``(score, doc_id)`` pairs, best first, ties by lower id.

    Complexity:
        Time O(N * T_q + N log N) -- one dictionary probe per document and query
        term, then a full sort; space O(N) for the scores.
    """
    unique_terms: List[str] = []
    seen: Dict[str, int] = {}
    for term in tokenizer.tokenize(query):
        if term not in seen:
            seen[term] = 1
            unique_terms.append(term)
    if not unique_terms or not counts:
        return []

    document_frequency: Dict[str, int] = {term: 0 for term in unique_terms}
    for table in counts:
        for term in unique_terms:
            if term in table:
                document_frequency[term] += 1

    n_docs = len(counts)
    average_length = sum(lengths) / n_docs
    idf = {
        term: math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
        for term, df in document_frequency.items()
        if df
    }

    scored: List[Tuple[float, int]] = []
    for doc_id, table in enumerate(counts):
        total = 0.0
        for term in unique_terms:
            tf = table.get(term, 0)
            if not tf:
                continue
            denominator = tf + BM25_K1 * (1.0 - BM25_B + BM25_B * lengths[doc_id] / average_length)
            total += idf[term] * tf * (BM25_K1 + 1.0) / denominator
        if total > 0.0:
            scored.append((total, doc_id))
    scored.sort(key=lambda pair: (-pair[0], pair[1]))
    return scored[:k]


def run(repeats: int = BENCH_REPEATS) -> Dict[str, object]:
    """Execute benchmark 1 and write its figure and tables.

    Args:
        repeats: Measurements per size per method.

    Returns:
        Summary mapping used by ``run_all`` and the report.

    Complexity:
        Time O(sum over sizes of N * queries * repeats) for the scan plus one
        index build per size; space O(corpus).
    """
    from engine import get_engine

    matplotlib_backend()
    import matplotlib.pyplot as plt

    engine = get_engine(verbose=False)
    corpus = shuffled_corpus(engine.news.documents)
    tokenizer = Tokenizer()
    sizes = tuple(size for size in SIZES if size < len(corpus)) + (len(corpus),)
    # Preparation for the scan, done once for the whole shuffled corpus and sliced
    # per size, so it is never inside a timed region.
    counts, lengths = tokenize_corpus([document.text for document in corpus], tokenizer)

    custom_mean: List[float] = []
    custom_std: List[float] = []
    naive_mean: List[float] = []
    naive_std: List[float] = []
    agreeing = 0
    comparisons = 0

    for size in sizes:
        index = InvertedIndex.build(corpus[:size], tokenizer, name=f"bench-{size}")
        scorer = BM25(index)
        size_counts, size_lengths = counts[:size], lengths[:size]

        for query in QUERIES:
            indexed_ids = [doc_id for _score, doc_id in scorer.search(query, 10)]
            scanned_ids = [
                doc_id
                for _score, doc_id in naive_search(size_counts, size_lengths, query, tokenizer)
            ]
            comparisons += 1
            agreeing += int(indexed_ids == scanned_ids)

        def run_custom() -> None:
            """Time the indexed search over the fixed query set."""
            for query in QUERIES:
                scorer.search(query, 10)

        def run_naive() -> None:
            """Time the pre-tokenised scan over the fixed query set."""
            for query in QUERIES:
                naive_search(size_counts, size_lengths, query, tokenizer, 10)

        mean, std = time_call(run_custom, repeats)
        custom_mean.append(mean / len(QUERIES) * 1000.0)
        custom_std.append(std / len(QUERIES) * 1000.0)

        mean, std = time_call(run_naive, repeats)
        naive_mean.append(mean / len(QUERIES) * 1000.0)
        naive_std.append(std / len(QUERIES) * 1000.0)

        print(
            f"[bench_query_time] N={size:>6d}  custom={custom_mean[-1]:8.3f} ms  "
            f"naive={naive_mean[-1]:10.3f} ms  ratio={naive_mean[-1] / custom_mean[-1]:7.1f}x"
        )

    agreement = agreeing / comparisons if comparisons else 0.0
    print(f"[bench_query_time] indexed and scanned top-10 identical: {agreeing}/{comparisons}")

    figure = plt.figure(figsize=(7.2, 4.2))
    axes = figure.add_subplot(1, 1, 1)
    axes.errorbar(
        sizes, custom_mean, yerr=custom_std, marker="o", linewidth=2,
        color=PALETTE["index"], label="custom inverted index + BM25",
    )
    axes.errorbar(
        sizes, naive_mean, yerr=naive_std, marker="s", linewidth=2,
        color=PALETTE["naive"], label="linear scan over pre-tokenised documents",
    )
    axes.set_xlabel("corpus size (documents, shuffled with seed %d)" % BENCH_SEED)
    axes.set_ylabel("mean query time (ms)")
    axes.set_title("Query time vs corpus size")
    axes.set_yscale("log")
    axes.legend(frameon=False)
    style_axes(axes)
    figure.tight_layout()
    path = figure_path("fig_1_query_time_vs_size.png")
    figure.savefig(path, dpi=160)
    plt.close(figure)

    write_csv(
        "table_1_query_time.csv",
        [
            "corpus_size", "custom_mean_ms", "custom_std_ms",
            "naive_mean_ms", "naive_std_ms", "speedup_x",
        ],
        [
            (size, f"{cm:.4f}", f"{cs:.4f}", f"{nm:.4f}", f"{ns:.4f}", f"{nm / cm:.2f}")
            for size, cm, cs, nm, ns in zip(sizes, custom_mean, custom_std, naive_mean, naive_std)
        ],
    )
    write_markdown_table(
        "table_1_query_time.md",
        f"Query time vs corpus size (mean of 5 fixed queries; corpus shuffled with seed "
        f"{BENCH_SEED}; scan over pre-tokenised documents)",
        ["corpus", "custom (ms)", "scan (ms)", "speedup"],
        [
            (size, f"{cm:.3f}", f"{nm:.3f}", f"{nm / cm:.1f}x")
            for size, cm, nm in zip(sizes, custom_mean, naive_mean)
        ],
    )
    return {
        "sizes": list(sizes),
        "custom_mean_ms": custom_mean,
        "naive_mean_ms": naive_mean,
        "figure": path,
        "max_speedup": max(nm / cm for cm, nm in zip(custom_mean, naive_mean)),
        "naive": "pre-tokenised linear scan",
        "shuffle_seed": BENCH_SEED,
        "top10_agreement": agreement,
    }


def main() -> int:
    """Run this benchmark on its own.

    Returns:
        Exit code.

    Complexity:
        Time proportional to the benchmark's own workload.
    """
    result = run()
    print(f"[{__spec__.name.split('.')[-1]}] summary keys: {sorted(result)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["run", "naive_search", "tokenize_corpus", "SIZES", "QUERIES"]
