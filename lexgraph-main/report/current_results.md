# LEXGRAPH-RAG: current research results

This is the concise report for the two supplied datasets. The long-form
[report](report.md) is retained as a historical analysis of an earlier build;
its measurements are not current.

## Data and build

| dataset | source loaded | indexed units | result |
|---|---|---:|---|
| 20 Newsgroups | `20news-single-split` | 19,202 posts, 20 categories | 1,979,598 tokens; 113,809 terms |
| Legal Case Reports | `legal-case-reports` | 3,890 cases | 23,993 citation records; 3,077 resolved graph edges |

The newsgroups loader indexes subject lines, drops 657 duplicate posts and
filters contraction stop words. The legal graph has 18 edge classes (the largest,
`unclassified`, holds the edges whose citation class is missing in the source) and
1,526 isolated cases. Of the class citation records,
22,381 could not be resolved to a case in this corpus slice; references
to cases outside the slice cannot be followed.

K-Means ran 60 iterations with inertia **18,314.51**. It stopped
at the 60-iteration cap rather than converging, so the clustering is a
budget-limited result. Its clustering scores were purity **0.3795**, NMI **0.4022**, and ARI **0.1279**. The largest cluster holds
29% of the posts (generic filler text), so the clusters are a rough
partition, not reliable semantic topics.

## Benchmark methodology

* **Scan baseline.** The naive comparator scans documents that were tokenised
  once, outside the timed region, and scores them with the same BM25 formula
  and a full sort. An earlier version re-tokenised every document on every
  query, which charged the scan for work an index builder pays once and
  reported a speedup of about 4,000x. That number was a methodology artefact
  and is retired; the indexed and scanned searches return the same top 10 in
  100% of the checked queries.
* **Corpus slices.** The loader emits posts sorted by newsgroup, so the corpus
  is shuffled with seed 42 before the 1,000 / 2,000 / 5,000 / 10,000 / 15,000 / full
  prefixes. Unshuffled, the first 1,000 posts are almost all one newsgroup.
* **K-Means comparison.** Both implementations cluster the same 4,000-post
  stratified sample (all 20 categories present in proportion) as the same
  sparse matrix, with k=20, seed, k-means++ and max_iter=60. The headline is a
  single run of each; sklearn with `n_init=10` is shown separately as a
  reference because ten restarts keep the best of ten optima.
* **ML path fallback.** If no query term is in the ML vocabulary, the query
  vector is empty and cluster pruning would be arbitrary, so the agent scores
  all documents with baseline BM25 instead. 6 of the 100 sampled queries
  did this; they are included in the pruning rows below, and their recall is 100%.

## Retrieval results

| experiment | measured result | interpretation |
|---|---|---|
| Indexed BM25 vs. pre-tokenised scan, full corpus (19,202 posts) | 1.078 ms vs. 16.433 ms (**15.2×**) | The index helps, and the gap grows with corpus size (3.8x at 1,000 posts). |
| K-Means pruning, probe 1 | 1.23× speedup; **44.1% Recall@10** | Fastest tested pruning setting, with substantial lost recall. |
| K-Means pruning, probe 2 | 1.09× speedup; **65.9% Recall@10** | More recall, smaller speedup. |
| K-Means pruning, probe 3 | 1.01× speedup; **74.3% Recall@10** | No tested setting combines strong recall with a large speedup. |
| K-Means quality, 19,202 posts | purity 0.3795; NMI 0.4022; ARI 0.1279 | Supports the recall limitation observed with cluster pruning. |
| K-Means vs. sklearn, 4,000 stratified posts | custom 6.6 s, inertia 3809.4, NMI 0.4055; sklearn (n_init=1) 1.8 s, inertia 3813.2, NMI 0.3866 | Comparable solution quality; the pure-Python fit is several times slower. sklearn with n_init=10: inertia 3803.5, NMI 0.3970. Timings of single fits include library warm-up. |
| Citation graph | 3,890 nodes; 3,077 edges | Querying `which cases cite 06_584` resolves Antipova v Minister for Immigration and finds connected cases. |

The comparison benchmark also found the custom hash table and top-K heap
slower than Python's built-in `dict` and `heapq`, respectively. This project
implements these structures to demonstrate their algorithms, not to outperform
the standard library. The optional `rank_bm25` comparison was unavailable in
the Python environment used for this run.

## Verification

The full test suite passed: **284 tests**. The build, benchmark suite, and
queries loaded the supplied datasets; the runtime no longer substitutes
synthetic corpora when a dataset is missing.

Example real-data queries:

```powershell
python main.py --query "hockey playoffs goalie" --k 3
python main.py --query "which cases cite 06_584" --k 3
```

Reproduce the build and measurements from the project directory:

```powershell
python main.py --build
python -m benchmarks.run_all
python -m pytest -q
```

`report/tables/summary.json`, the CSV/Markdown tables, and `report/figures/`
contain the machine-readable benchmark summary and generated figures for this
run. Timings depend on the machine and should be treated as measurements of
this run, not universal performance guarantees.
