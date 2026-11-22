# LEXGRAPH-RAG

A hybrid, agentic information-retrieval engine over two real corpora — the
**20 Newsgroups** dataset and the **Legal Case Reports** dataset — built to show
three fields in one system:

* **Information retrieval** — a from-scratch inverted index and Okapi BM25.
* **Machine learning** — TF-IDF vectorisation and K-Means used as a *cluster
  pruning* accelerator, measured honestly including its recall cost.
* **Graph theory** — a typed, directed citation graph with BFS, shortest paths
  and component queries.

The engine uses **no `dict`/`set` as a lookup structure, and imports no
`heapq`, `networkx`, `scikit-learn` or `numpy`**, in `structures/`, `core/` or
`ml/`. `tests/test_purity.py` parses each module's AST, fails on a forbidden
import, and fails on any empty `{}`/`set()`, comprehension or zero-argument
`dict()`/`set()` built inside engine code, so the constraint is enforced rather
than promised.

---

## Quick start

```bash
python -m pip install -r requirements.txt

python main.py --build                                  # build and cache the real datasets
python main.py --query "hockey playoffs goalie" --k 5
python main.py --query "hockey playoffs goalie" --mode ml --compare
python main.py --query "which cases cite 06_584"
python main.py --interactive
python main.py --serve                                  # workbench UI at http://127.0.0.1:8000
python -m benchmarks.run_all                            # every figure and table
pytest                                                  # 284 tests
```

Python 3.10+ is required (`str | None` style typing is avoided, so 3.9 may work,
but only 3.10 was verified).

## Engine and execution flow

The research engine is assembled in `engine.py`; `main.py` is its command-line
entry point, and `web/server.py` exposes the same engine to the browser. The
core query flow is:

```text
main.py / web request
        ↓
engine.get_engine() ── load cache/engine.pkl, or build if missing/stale
        ↓
ReActAgent: classify the query and choose a path
        ├── citation query → resolve case → BFS over the legal citation graph
        ├── lexical baseline → tokenize → inverted index → BM25 → top-K heap
        └── lexical ML → TF-IDF → choose clusters → restricted BM25 → top-K heap
        ↓
ranked results, answer, and timing/statistics
```

`python main.py --build` explicitly loads the datasets, builds both indexes and
the citation graph, fits TF-IDF/K-Means, wires the agent, and writes the cache.
After that, query commands reuse the cache. If it is absent or stale, query
commands build it automatically. The `ml` mode is an optional speed/recall
trade-off; `baseline` searches all matching postings. The agent is rule-based:
citation-related words select the graph path, while other queries use lexical
search.

---

## Datasets: which data produced which results

The engine requires the two original datasets and fails with a clear error if
either one is missing. Synthetic documents are used only as small fixtures in
the unit tests; they are not a runtime fallback or a source for research
results. See [current_results.md](report/current_results.md) for measurements
from the supplied archives. [report.md](report/report.md) preserves the
detailed analysis from an earlier build and its historical measurements.

| dataset | where it must live | expected layout | used for |
|---|---|---|---|
| 20 Newsgroups (Mitchell, 1997) | `data/raw/20newsgroups/` (the supplied single-split archive) or `data/raw/20news-bydate-{train,test}/` | one directory per newsgroup, one file per post | lexical retrieval and clustering |
| Legal Case Reports (Galgani, 2010) | `data/raw/corpus/` | one XML file per case in a nested year directory tree | all relational/graph numbers (3,890 cases, 3,077 citation edges) |

* The supplied `twenty+newsgroups.zip` contains `20_newsgroups.tar.gz`; extract
  that archive under `data/raw/` and name its folder `20newsgroups`. The supplied
  `legal+case+reports.zip` already contains the `corpus/` folder; extract it
  under `data/raw/`.
* The 20 Newsgroups path can also be set with `LEXGRAPH_NEWSGROUPS`; the legal
  corpus is discovered under `data/raw` (`corpus/`, or `legal/`).
* Body cleaning for newsgroups strips quoted lines (`> ...`) and everything
  after the `-- ` signature delimiter, per the brief.
* Legal documents are parsed with regular expressions, **not** ElementTree: the
  corpus XML is not well-formed (`<catchphrase "id=c0">`, unquoted attribute
  values). Index text = catchphrases (boosted ×3) + body sentences; edges are
  case → cited case typed by the catchphrase class.
* The active engine reports the loaded corpus source in the build output and in
  the workbench API. For the supplied archives, expect
  `20news-single-split` and `legal-case-reports`.

---

## Command line

| command | what it does |
|---|---|
| `python main.py --build` | parse both corpora, build every index, fit K-Means, write `cache/engine.pkl` |
| `python main.py --query "..." --mode baseline --k 10` | BM25 over the full corpus |
| `python main.py --query "..." --mode ml --probe-clusters 2` | K-Means pruning, then BM25 |
| `python main.py --query "..." --compare` | also run the baseline and report recall |
| `python main.py --query "which cases cite 06_584"` | routes to the relational path automatically |
| `python main.py --explain "hockey playoffs goalie" --doc 3870` | per-term BM25 breakdown |
| `python main.py --interactive` | REPL with `:mode`, `:k`, `:probe`, `:depth`, `:build`, `:quit` |
| `python main.py --serve --port 8000` | workbench web UI + JSON API (8000 is the default) |

Every query prints the ReAct trace:

```text
[AGENT][REASON] classify query intent
[AGENT][ACT] run graph traversal or lexical retrieval
[AGENT][OBSERVE] report matches, timings and search statistics
[AGENT][ANSWER] summarize the strongest result
```

---

## Cache format

`cache/engine.pkl` is a **single pickle** (about 211 MiB for the supplied
datasets) containing serialized engine state. Every custom structure is
serialized through a `to_state()` method and rebuilt with `from_state()`.
Because pickle files can execute code when loaded, only use a cache you built
yourself or otherwise trust.

A **fingerprint** is stored beside the payload:

```python
{'version': 2, 'news': 19859, 'legal': 3890, 'vocab': 5000,
 'min_df': 2, 'k': 20, 'max_iter': 60, 'seed': 42, 'tokenizer': 'default-v1'}
```

It is compared with the current `config.py` on load, so changing a build
parameter invalidates the cache instead of silently serving a stale model. A
schema change requires bumping `CACHE_VERSION` in `engine.py`.

Pickle was chosen over a hand-written text format because the payload is about
1.45 M postings plus 19,859 documents; a text format would triple the size and add a
parser with its own bugs, for a file that is machine-local and regenerated by
`--build`. The trade-off is that the cache is not portable across Python
versions — documented, and fixed by rebuilding.

---

## Project layout

```text
lexgraph_rag/
├── config.py                 every tunable, with the reason for its value
├── engine.py                 assembly, pickle cache, fingerprint validation
├── main.py                   CLI: --build --query --interactive --serve --explain
├── data/
│   ├── documents.py          the Document record
│   ├── load_newsgroups.py    20 Newsgroups loader (bydate / 18828)
│   └── load_legal_cases.py   Legal Case Reports XML loader + citation records
├── structures/
│   ├── hash_table.py         polynomial hash, chaining, PostingsTable
│   ├── min_heap.py           binary heap + bounded TopKHeap
│   ├── graph.py              typed directed citation graph + ring-buffer BFS
│   └── sparse_vector.py      sorted parallel arrays, dot / cosine / distance
├── core/
│   ├── tokenizer.py          hand-written tokeniser + light Porter stemmer
│   ├── inverted_index.py     postings, doc lengths, RestrictedView, ClusterFilter
│   ├── bm25.py               OKapi BM25 + per-term explanation
│   └── agent.py              rule-based ReAct agent, three paths
├── ml/
│   ├── vectorizer.py         TF-IDF, top-M by df, smoothed idf, L2
│   ├── kmeans.py             k-means++ seeding, sparse Lloyd, predict_top_n
│   └── evaluation.py         purity, NMI, ARI, confusion matrix (from scratch)
├── benchmarks/
│   ├── bench_scalability.py  query time vs corpus size
│   ├── bench_query_time.py   baseline vs ML-accelerated, Recall@K
│   ├── bench_kmeans.py       inertia curve, PCA scatter, confusion heatmap
│   ├── bench_graph.py        graph statistics, BFS scaling, depth profiles
│   ├── compare_existing.py   vs dict / heapq / rank_bm25 / sklearn / networkx
│   └── run_all.py            regenerates every figure and table
├── tests/                    284 tests (pytest)
│   └── synthetic_data.py     tiny fixtures for fast unit tests only
│   └── test_data_loaders.py  ensures missing real corpora fail clearly
├── web/
│   ├── server.py             JSON API + static workbench
│   ├── workbench.html        Search / Tests / Complexity / Results views
│   ├── run_tests.py          writes report/tables/tests.json
│   └── screenshot.py         optional UI screenshot check
├── docs/
│   ├── complexity.md         complexity proofs for every component
│   └── design_decisions.md   why important implementation choices were made
└── report/
    ├── current_results.md    concise report for the supplied datasets
    ├── report.md             archived detailed report from the earlier build
    ├── report_sections/      source sections for the archived report
    ├── defense_script.md     5-minute defense, measured numbers only
    ├── figures/              PNGs from the benchmarks
    ├── tables/               benchmark data, summary.json, test results
    ├── diagrams/             Mermaid sources and SVG diagrams
    ├── bm25_worked_example.py   regenerates the hand-traced example
    ├── build_diagrams.py        writes the Mermaid and SVG diagrams
    └── generate_report.py       writes the per-function API table
```

---

## Results

See [the concise current report](report/current_results.md) for measurements
from the supplied datasets. The long-form [historical report](report/report.md)
is retained for its earlier corpus build and should not be used as current
benchmark evidence.

---

## Known limitations

* **Lexical only.** No embeddings: `goaltender` does not match `goalie` unless
  the light stemmer maps it. The light Porter stemmer covers steps 1a/1b and a
  trimmed step 4, not the full algorithm.
* **Pruning trades recall for speed.** Consult the current benchmark report
  before using the ML-pruned search path.
* **Local citation slice.** References to cases outside the supplied corpus
  cannot be followed in its citation graph.
* **Single-user web server.** Loopback-only, `Host`-checked, static whitelist,
  no authentication or concurrency control.
* **Verified on Windows 11 / CPython 3.10 only.** The code is platform-neutral;
  the timings are not portable claims.

---

## Requirements

`requirements.txt` lists only what the *benchmarks and tests* need beyond the
standard library: `numpy`, `matplotlib`, `scikit-learn`, `pytest`, plus
`rank_bm25` and `networkx` for the comparison benchmark. The engine itself uses
nothing but the standard library.
