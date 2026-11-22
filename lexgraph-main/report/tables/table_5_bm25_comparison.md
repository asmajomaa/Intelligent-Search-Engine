# BM25 / TF-IDF ranking comparison (identical tokenisation)

| implementation | query time | ratio vs mine | agreement |
|---|---|---|---|
| custom BM25 | 0.984 ms/query | 1.000 | reference |
| sklearn TF-IDF + cosine | 23.957 ms/query | 0.04x | top-10 overlap 70.8% |
