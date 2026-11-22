# Query time vs corpus size (mean of 5 fixed queries; corpus shuffled with seed 42; scan over pre-tokenised documents)

| corpus | custom (ms) | scan (ms) | speedup |
|---|---|---|---|
| 1000 | 0.091 | 0.342 | 3.8x |
| 2000 | 0.156 | 0.705 | 4.5x |
| 5000 | 0.326 | 2.961 | 9.1x |
| 10000 | 0.565 | 7.021 | 12.4x |
| 15000 | 0.841 | 11.268 | 13.4x |
| 19202 | 1.078 | 16.433 | 15.2x |
