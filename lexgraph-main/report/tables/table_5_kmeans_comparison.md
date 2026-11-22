# K-Means comparison on 4000 stratified documents (k=20, same sparse matrix, same seed; headline rows are single runs)

| implementation | fit time | inertia | NMI vs labels |
|---|---|---|---|
| custom K-Means | 6631 ms | 3809.4 | 0.4055 |
| sklearn.cluster.KMeans (n_init=1) | 1801 ms | 3813.2 | 0.3866 |
| sklearn.cluster.KMeans (n_init=10, reference) | 1139 ms | 3803.5 | 0.3970 |
