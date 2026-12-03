# Presentation outlines: Wholesale Customers segmentation

## Full version — 10–15 minutes (11 slides)

1. **Title and question** (0:45) — Can annual purchases form stable, interpretable customer patterns? Note: Clusters are algorithmic patterns, not true labels.
2. **Data and scope** (1:00) — 440 Portuguese wholesale clients; six annual m.u. categories; Channel/Region held out of clustering. Note currency/time period unknown.
3. **Quality checks and decisions** (1:00) — no missing/exact duplicates; retain zeros and 42 IQR-flagged clients; explain why big buyers are plausible.
4. **Why log + scale** (1:00) — right-skew/outliers; log1p retains zero; standardized Euclidean distances. Show `01_raw_histograms.png` and `02_log_histograms.png`.
5. **Models and evaluation** (1:15) — K-means (centroids) and Ward hierarchical (nested merges); same six features and Euclidean silhouette. Show `07_k_selection.png`.
6. **Choosing k: ambiguity is a result** (1:15) — k=2 silhouette .290, k=3 .259; retain k=3 for profiles but present k=2 alternative. Explain no magic elbow.
7. **Comparison and stability** (1:15) — k=3 Ward .255; ARI .444 vs K-means. K-means seed ARI .994; stable algorithm, not external proof.
8. **What the three profiles look like** (1:30) — Cluster 1 n=212 fresh/frozen-focused; Cluster 2 n=81 grocery/detergent-focused; Cluster 3 n=147 broad high-spend. Use `cluster_profiles.csv`.
9. **Visualization and external descriptive check** (1:00) — PCA only visualization (71.3% in two PCs); Channel aligns, Region does not. Show `09_pca_kmeans_k3.png`.
10. **Sensitivity and limitations** (1:00) — raw scale changes memberships (ARI .082); outlier removal changes them (ARI .448); one distributor, annual totals, no causality.
11. **Conclusion and careful use** (0:45) — useful hypotheses for assortment/service tests; say k=3 is interpretable but k=2 is equally defensible if separation is prioritized.

## Short version — 5–7 minutes (6 slides)

1. **Question and data** (0:50) — question, 440 clients, six spending variables only; Channel/Region descriptive only.
2. **Data decisions and preprocessing** (1:00) — no missing; keep large/zero spend; log1p + scale. Show raw-vs-log figure.
3. **Methods and how k was evaluated** (1:00) — K-means and Ward; same Euclidean silhouette; k=2 best separation, k=3 profile view.
4. **Results: three patterns** (1:30) — fresh/frozen-focused (212); grocery/detergent-focused (81); broad high-spend (147). Use profile table/PCA.
5. **How much to trust it** (1:00) — K-means stable, but method/k/preprocessing sensitivity; Channel association but no Region association.
6. **Conclusion** (0:40) — segments are planning hypotheses, not real categories; choose k=2 for simplicity or k=3 for nuanced interpretation.
