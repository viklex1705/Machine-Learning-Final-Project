# Wholesale Customers: An Unsupervised Segmentation Study

## Introduction and question

This project asks: **Can wholesale customers be grouped into meaningful, stable, interpretable segments based on annual purchasing patterns across six product categories?** The data are the UCI Wholesale Customers data (Cardoso, 2013), containing 440 clients of one wholesale distributor. A row is one client. Six annual spending measures—Fresh, Milk, Grocery, Frozen, Detergents_Paper, and Delicassen—are recorded in monetary units (m.u.). The currency and data-collection period are unknown. Channel (Horeca or Retail) and Region (Lisbon, Oporto, or Other) describe clients but are not clustering inputs.

This is an unsupervised problem. There is no target label and a cluster number is not an accuracy score or a real customer type. The aim is to find useful patterns while making the analytic choices visible and checking whether the patterns hold up.

## Data and cleaning decisions

The file has 440 rows and eight original columns. All six spending variables load as integers; Channel and Region were explicitly converted to categorical fields, retaining their original codes and adding readable label columns. There are no missing values and no exact duplicate rows. The code also checks duplicate profiles among the six spending columns; none were silently dropped because identical purchases do not establish that two customers are the same customer. Zero spending is retained: it can be a valid annual non-purchase rather than a missing value.

The raw distributions are strongly right-skewed, with especially extreme spending values. An IQR rule on log1p values flags 42 clients in at least one category (Fresh=16, Milk=4, Grocery=2, Frozen=10, Detergents_Paper=2, Delicassen=14). These are plausible large customers, so the primary analysis keeps all 440 clients. Excluding them is reported as a sensitivity analysis rather than presented as cleaning.

![Raw and transformed distributions](figures/01_raw_histograms.png)

## Methods

Clustering uses only the six spending variables. Each is transformed with log1p, which reduces the leverage of highly right-skewed monetary amounts and accommodates zero, then standardized. Scaling matters because K-means and Ward clustering use Euclidean distance; without it, categories with larger numeric variance dominate. In unsupervised descriptive clustering there is no held-out prediction task, so this transformation and scaling are fit on all 440 rows.

K-means and Ward hierarchical clustering are compared. K-means partitions observations around centroids and is efficient and easy to profile, but it favors compact, roughly spherical Euclidean groups and can be sensitive to representation and initialization. It uses `random_state=42` and `n_init=30`. Ward linkage successively merges observations to minimize within-cluster variance; it exposes nested structure in a dendrogram but can be affected by outliers and does not revise earlier merges. Both methods use the same six-feature log1p-standardized representation; Ward uses Euclidean distance. Therefore their silhouette scores are directly comparable.

![k selection and comparable silhouettes](figures/07_k_selection.png)

## Evaluation and results

For k=2 through k=8, the highest K-means silhouette is k=2 (0.290); its groups contain [252, 188]. At k=3, K-means has silhouette 0.259 and sizes [81, 212, 147]; Ward has 0.255 and sizes [262, 125, 53]. The k=3 K-means/Ward ARI is 0.444, so they agree only moderately on exact membership. At k=2 their ARI is higher (0.639). The elbow is gradual rather than decisive. I retain k=3 as an interpretable main view while explicitly treating k=2 as a credible simpler alternative; a reader who prioritizes separation should choose k=2.

K-means k=3 is highly stable to initialization: across 20 seeds, ARI averages 0.994 (range 0.968–1.000). Across 20 random 80% subsamples, repeated K-means ARI averages 0.995 (range 0.966–1.000). This supports computational stability, but it does not externally validate the segments.

The sensitivity results are consequential. On raw standardized spending (no log), k=3 silhouette rises to 0.548, but membership agreement with the baseline is only ARI=0.082; large-volume customers dominate that representation. Removing IQR-flagged cases leaves 398 clients, gives silhouette 0.231, and agreement 0.448. Moving from k=3 to k=2 has ARI=0.548. Thus preprocessing, outlier inclusion, and k change boundaries; the main result is a useful summary, not a discovered natural taxonomy.

PCA is strictly a visualization. PC1 and PC2 explain 44.1% and 27.2% of variance (71.3% together). The plot is informative but cannot show all structure used by the six-dimensional clustering.

The numerical diagnostics should be read together rather than as a contest for a single winner. Silhouette compares average within-cluster cohesion with separation from the nearest other cluster, so values near 0 indicate overlap and higher values indicate clearer separation. It favors k=2 here, but it does not decide whether a coarser business summary is more useful than a three-profile description. Inertia necessarily decreases as k increases and is therefore used only to look for a diminishing-return bend. It is not comparable across methods. The Ward dendrogram supplies a second view of nested merges, but its branch heights are not a universal threshold for the “correct” number of clusters.

ARI provides a complementary check. Unlike accuracy, it compares whether pairs of observations are placed together in two partitions after correcting for agreement that would occur by chance; it is invariant to arbitrary cluster-ID names. The high repeated K-means ARI says that the optimization lands on nearly the same solution under the chosen representation. The moderate K-means-versus-Ward ARI asks a different question: reasonable clustering algorithms make different boundary decisions in this overlapping data. Reporting that disagreement is more informative than selecting the most flattering metric.

![PCA visualization](figures/09_pca_kmeans_k3.png)

## Cluster profiles in original units

The retained k=3 K-means solution was ordered by median total spend solely to make the labels readable. Cluster 1 (n=212), **fresh/frozen-focused lower-volume**, has mean total spending of 21,081 m.u. and is dominated by Fresh (56.9% of its mean total) and Frozen (15.5%). Cluster 2 (n=81), **grocery/detergent-focused**, has mean total 29,303 m.u.; Grocery (42.5%), Milk (24.2%), and Detergents_Paper (18.7%) dominate. Cluster 3 (n=147), **broad high-spend**, has the highest mean total, 52,903 m.u., and a comparatively broad mix: Fresh 32.2%, Grocery 25.2%, Milk 20.0%, and Detergents_Paper 9.4%. Medians are included in `cluster_profiles.csv` and the notebook because means are pulled upward by large buyers.

The patterns are driven by both volume and mix. Cluster 3 is clearly highest volume, while Cluster 1 and Cluster 2 differ strongly in mix despite closer totals. The largest between-cluster variation in standardized mean profiles is Fresh, then Grocery, Detergents_Paper, Milk, and Frozen; Delicassen separates clusters least. These evidence-based names are shorthand, not claims about customer identities.

For transparency, the profile table includes both means and medians. A mean answers “what is the average monetary exposure represented by the cluster,” whereas the median describes a more typical client when spending is skewed. For example, the broad high-spend cluster has a mean total above its median total, showing that a few especially large accounts still influence the raw-unit summary even after log transformation was used for clustering. Shares of each cluster’s mean total make the mix comparison explicit: they avoid confusing a high dollar value merely caused by overall account scale with a category that dominates the customer’s basket.

## Relationship to Channel and Region

Channel aligns strongly but imperfectly with the discovered patterns. Cluster 1 is 98.6% Horeca, while Clusters 2 and 3 are 59.3% and 61.9% Retail, respectively. The Channel chi-square association is large (χ²=178.4, p<.001), but this is descriptive: Channel was excluded from clustering and the association neither proves cluster validity nor causation. Region shows no clear association (χ²=3.44, p=0.488); all three clusters are mostly Other region (68.9%, 70.4%, and 76.9%).

## Business use, limitations, and conclusion

A distributor could test—not assume—three uses: tailored fresh/frozen ordering support for Cluster 1; grocery and detergents/paper bundles or delivery planning for Cluster 2; and broader account-management attention for Cluster 3. Any intervention should be piloted and evaluated because clustering describes historic patterns rather than response to treatment.

Before operational use, the distributor should check whether the profiles persist in a later period and whether they add information beyond simple customer spend volume and Channel. A small trial could compare a segment-informed offer against the current practice and measure response, margin, service cost, and customer retention. It would also be sensible to ask account managers whether a pattern has a plausible operational interpretation. Those checks turn an exploratory segmentation into a decision aid; they are intentionally outside the evidence provided by this data set.

The analysis covers one distributor and only 440 clients in Portugal. Unknown currency and time period limit interpretation; annual totals hide seasonality, customer size, margins, and purchase frequency. Results depend on log transformation, scaling, outlier treatment, distance, and k. Silhouettes are modest, especially at k=3, and Ward and K-means do not fully agree. There are no causal claims and no validation against future behavior or external outcomes.

Overall, the data support stable algorithmic purchasing patterns, especially a fresh/frozen-oriented group, a grocery/detergent-oriented group, and a broader high-spend group. The strongest separation favors k=2, whereas k=3 adds a useful but more ambiguous level of detail. That ambiguity is a central finding to communicate rather than a result to conceal.

All reported values, figures, sensitivity checks, and profile tables are generated by `analysis_pipeline.py` with seed 42; the notebook reruns that pipeline before displaying results. This makes the analysis traceable and avoids manually copied or hard-coded numerical claims.
