# Baseline vs ML-accelerated BM25 (100 sampled queries, k=10; queries with no ML-vocabulary term fall back to baseline BM25)

| probe | baseline ms | ML ms | speedup | recall@10 | pool | pool % | scored | scored % |
|---|---|---|---|---|---|---|---|---|
| 1 | 1.089 | 0.883 | 1.23 | 44.1% | 5165 | 26.9% | 214 | 1.1% |
| 2 | 1.089 | 0.995 | 1.09 | 65.9% | 7285 | 37.9% | 385 | 2.0% |
| 3 | 1.089 | 1.073 | 1.01 | 74.3% | 8806 | 45.9% | 511 | 2.7% |
