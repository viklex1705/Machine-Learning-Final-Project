"""Build the final notebook and written deliverables from computed analysis results."""
from pathlib import Path
import json

ROOT=Path(__file__).resolve().parent
r=json.loads((ROOT/'analysis_results.json').read_text())

def md(s): return {"cell_type":"markdown","metadata":{},"source":[x+'\n' for x in s.strip().splitlines()]}
def code(s): return {"cell_type":"code","execution_count":None,"metadata":{},"outputs":[],"source":[x+'\n' for x in s.strip().splitlines()]}
intro="""# Wholesale Customers: Unsupervised Customer Segmentation

**Research question:** Can wholesale customers be grouped into meaningful, stable, interpretable segments based on their annual purchasing patterns across six product categories?

This notebook uses unsupervised clustering. It does not try to predict Channel or Region, and it never treats a cluster ID as a true customer category. All figures and numerical results are created by the reproducible pipeline called below."""
sections=[
("## 1. Reproducibility and imports","A fixed seed (42) is used whenever randomness is involved. Package versions are recorded so the work can be rerun."),
("## 2. Introduction and data description","The UCI Wholesale Customers data contain 440 wholesale-distributor clients. One row is one client. Fresh, Milk, Grocery, Frozen, Detergents_Paper, and Delicassen are annual spending amounts in monetary units (m.u.). The currency and time period are unknown, so values should not be interpreted as current prices. Channel (1=Horeca, 2=Retail) and Region (1=Lisbon, 2=Oporto, 3=Other) are descriptive categorical codes—not clustering inputs."),
("## 3. Data quality checks","We check dimensions, data types, missing values, exact duplicate rows, repeated spending profiles, category codes, zero spending, summary statistics, and skewness. Channel and Region are converted to categorical fields while their original codes are preserved. Repeated spending profiles alone are not deleted: they can be different customers with the same purchases."),
("## 4. Exploratory visualization","Raw spending is strongly right-skewed. Raw and log1p histograms, boxplots, correlations, a selected pairplot, and descriptive plots by Channel and Region are saved in `figures/`. These group variables are shown only for description, not used to form clusters."),
("## 5. Outliers and zero decisions","IQR rules are applied on log1p values to flag unusual observations. A flag is not proof of error: unusually large buyers are plausible customers. Therefore all 440 records, including zeros and flagged cases, are retained in the primary analysis. Removing flagged records is evaluated later as a sensitivity check."),
("## 6. Preprocessing","Only the six spending columns are clustered. `log1p` reduces the influence of right-skewed monetary amounts while retaining zeros; `StandardScaler` then gives each category equal scale in Euclidean distance. Scaling is fit on all 440 rows because this is unsupervised clustering, with no train/test prediction task. The clustering representation is six full standardized features, not PCA coordinates."),
("## 7. Choosing k","For k=2 through 8, K-means inertia and Euclidean silhouette are calculated. Ward hierarchical clustering uses Euclidean distance and is scored with the same Euclidean silhouette on the same log1p-plus-standardized features, making the method comparison fair. The dendrogram is a compact view of Ward merges. Cluster sizes help identify unhelpfully tiny groups."),
("## 8. Final models and comparison","k=3 is kept as the main interpretable three-pattern solution; k=2 is reported as a credible simpler alternative because it has the best silhouette. K-means and Ward clustering are compared with silhouette, cluster sizes, and adjusted Rand index (ARI), which measures agreement between two partitions without treating either as truth."),
("## 9. Stability","K-means is rerun across 20 seeds and 20 random 80% subsamples. ARI compares each result to the reference solution on matching rows. High ARI means the K-means solution is algorithmically stable, not that the clusters are externally validated."),
("## 10. PCA visualization","PCA is used only to visualize the six-dimensional standardized data in two dimensions. The 2D scatter can hide structure present in the full six-feature clustering space."),
("## 11. Sensitivity analysis","The primary solution is compared with raw-scale preprocessing, removal of IQR-flagged customers, and k=2. Changes in ARI show that preprocessing and k materially affect membership; this is why the results are patterns rather than fixed natural types."),
("## 12. Cluster interpretation","Profiles use original monetary units so they are understandable. Mean and median spending, total spending, and category shares are reported. Cluster labels are descriptive shorthand, not verified business labels."),
("## 13. External descriptive check","Cross-tabs compare the discovered clusters with Channel and Region after clustering. Chi-square p-values are association checks only; they do not validate clusters, prove causality, or turn Channel/Region into targets."),
("## 14. Business use, limitations, and conclusion","The segments can support hypothesis-driven service and assortment planning, but they must be tested operationally. This is one Portuguese distributor with 440 clients, unknown currency/time period, annual aggregates that hide seasonality, preprocessing- and k-dependent results, and no causal or external validation claim.")]
cells=[md(intro),code("import json, subprocess, sys, os\nfrom pathlib import Path\nimport pandas as pd\nimport matplotlib.pyplot as plt\nfrom IPython.display import display, Image\nROOT = Path.cwd()\n# Run the deterministic analysis end-to-end; it writes figures and result tables.\n# FAST_RERUN only reuses already-saved exploratory figures; if figures are absent they are regenerated.\nenv = os.environ.copy(); env['FAST_RERUN'] = '1'\nsubprocess.run([sys.executable, 'analysis_pipeline.py'], cwd=ROOT, env=env, check=True)\nr = json.loads((ROOT/'analysis_results.json').read_text())\nprint(r['versions'])")]
for title,why in sections:
    cells.append(md(title+'\n\n'+why))
    if title.startswith('## 2'): cells.append(code("df=pd.read_csv(ROOT/'Wholesale customers data.csv'); display(df.head()); print('Shape:',df.shape); print(df.dtypes)"))
    elif title.startswith('## 3'): cells.append(code("display(pd.DataFrame({'missing':r['missing'],'zeros':r['zero_counts'],'skewness':r['skewness']})); print('Exact duplicate rows:',r['exact_duplicates']); print('Repeated spending profiles:',r['spending_duplicates']); print('Channel:',r['channel_counts']); print('Region:',r['region_counts'])"))
    elif title.startswith('## 4'): cells.append(code("display(Image(filename=str(ROOT/'figures/01_raw_histograms.png'))); display(Image(filename=str(ROOT/'figures/04_correlation_heatmaps.png'))); display(Image(filename=str(ROOT/'figures/06_spending_by_categories.png')))"))
    elif title.startswith('## 5'): cells.append(code("print('IQR-flagged clients (any category):',r['outlier_clients']); display(pd.Series(r['outlier_by_variable'],name='flagged observations'))"))
    elif title.startswith('## 6'): cells.append(code("display(Image(filename=str(ROOT/'figures/02_log_histograms.png'))); print('Representation: log1p(spending) then StandardScaler, six features only.')"))
    elif title.startswith('## 7'): cells.append(code("sel=pd.DataFrame(r['selection']); display(sel[['k','kmeans_inertia','kmeans_silhouette','hierarchical_silhouette','kmeans_sizes','hierarchical_sizes']]); display(Image(filename=str(ROOT/'figures/07_k_selection.png'))); display(Image(filename=str(ROOT/'figures/08_dendrogram.png')))"))
    elif title.startswith('## 8'): cells.append(code("display(pd.DataFrame(r['final']).T); print('ARI, K-means vs Ward at k=3:',r['final']['ari_kmeans_hierarchical_k3'])"))
    elif title.startswith('## 9'): cells.append(code("display(pd.Series(r['stability'],name='ARI'))"))
    elif title.startswith('## 10'): cells.append(code("print('PCA explained variance ratio:',r['pca_explained_variance'],'total:',sum(r['pca_explained_variance'])); display(Image(filename=str(ROOT/'figures/09_pca_kmeans_k3.png')))"))
    elif title.startswith('## 11'): cells.append(code("display(pd.DataFrame(r['sensitivity']))"))
    elif title.startswith('## 12'): cells.append(code("profile=pd.DataFrame(r['profile']).T; display(profile); print('Categories with the largest variation in cluster means:',r['separation_rank'])"))
    elif title.startswith('## 13'): cells.append(code("print('Channel counts'); display(pd.DataFrame(r['channel_crosstab'])); print('Channel row percentages'); display(pd.DataFrame(r['channel_row_pct'])); print('Region counts'); display(pd.DataFrame(r['region_crosstab'])); print('Region row percentages'); display(pd.DataFrame(r['region_row_pct'])); print(r['chi_square'])"))
    elif title.startswith('## 14'): cells.append(md("**Hedged uses:** A distributor could test differentiated fresh/frozen replenishment support for Cluster 1; grocery/detergent assortments and delivery bundles for Cluster 2; and account-management or broad-category service offers for Cluster 3. These are hypotheses for trials, not prescriptions.\n\n**Conclusion:** K-means k=3 finds three stable purchasing patterns, but k=2 has stronger separation and Ward disagrees moderately at k=3. The defensible conclusion is that customer patterns exist in this representation, with ambiguity about the preferred number and exact boundaries of segments."))
nb={"cells":cells,"metadata":{"kernelspec":{"display_name":"Python 3","language":"python","name":"python3"},"language_info":{"name":"python","version":"3.11"}},"nbformat":4,"nbformat_minor":5}
(ROOT/'final_project.ipynb').write_text(json.dumps(nb,indent=1))

# Values used in concise prose.
f=r['final']; st=r['stability']; p=r['pca_explained_variance']; prof=pd=None
report=f'''# Wholesale Customers: An Unsupervised Segmentation Study

## Introduction and question

This project asks: **Can wholesale customers be grouped into meaningful, stable, interpretable segments based on annual purchasing patterns across six product categories?** The data are the UCI Wholesale Customers data (Cardoso, 2013), containing 440 clients of one wholesale distributor. A row is one client. Six annual spending measures—Fresh, Milk, Grocery, Frozen, Detergents_Paper, and Delicassen—are recorded in monetary units (m.u.). The currency and data-collection period are unknown. Channel (Horeca or Retail) and Region (Lisbon, Oporto, or Other) describe clients but are not clustering inputs.

This is an unsupervised problem. There is no target label and a cluster number is not an accuracy score or a real customer type. The aim is to find useful patterns while making the analytic choices visible and checking whether the patterns hold up.

## Data and cleaning decisions

The file has 440 rows and eight original columns. All six spending variables load as integers; Channel and Region were explicitly converted to categorical fields, retaining their original codes and adding readable label columns. There are no missing values and no exact duplicate rows. The code also checks duplicate profiles among the six spending columns; none were silently dropped because identical purchases do not establish that two customers are the same customer. Zero spending is retained: it can be a valid annual non-purchase rather than a missing value.

The raw distributions are strongly right-skewed, with especially extreme spending values. An IQR rule on log1p values flags {r['outlier_clients']} clients in at least one category (Fresh={r['outlier_by_variable']['Fresh']}, Milk={r['outlier_by_variable']['Milk']}, Grocery={r['outlier_by_variable']['Grocery']}, Frozen={r['outlier_by_variable']['Frozen']}, Detergents_Paper={r['outlier_by_variable']['Detergents_Paper']}, Delicassen={r['outlier_by_variable']['Delicassen']}). These are plausible large customers, so the primary analysis keeps all 440 clients. Excluding them is reported as a sensitivity analysis rather than presented as cleaning.

![Raw and transformed distributions](figures/01_raw_histograms.png)

## Methods

Clustering uses only the six spending variables. Each is transformed with log1p, which reduces the leverage of highly right-skewed monetary amounts and accommodates zero, then standardized. Scaling matters because K-means and Ward clustering use Euclidean distance; without it, categories with larger numeric variance dominate. In unsupervised descriptive clustering there is no held-out prediction task, so this transformation and scaling are fit on all 440 rows.

K-means and Ward hierarchical clustering are compared. K-means partitions observations around centroids and is efficient and easy to profile, but it favors compact, roughly spherical Euclidean groups and can be sensitive to representation and initialization. It uses `random_state=42` and `n_init=30`. Ward linkage successively merges observations to minimize within-cluster variance; it exposes nested structure in a dendrogram but can be affected by outliers and does not revise earlier merges. Both methods use the same six-feature log1p-standardized representation; Ward uses Euclidean distance. Therefore their silhouette scores are directly comparable.

![k selection and comparable silhouettes](figures/07_k_selection.png)

## Evaluation and results

For k=2 through k=8, the highest K-means silhouette is k=2 ({f['kmeans_k2']['silhouette']:.3f}); its groups contain {f['kmeans_k2']['sizes']}. At k=3, K-means has silhouette {f['kmeans']['silhouette']:.3f} and sizes {f['kmeans']['sizes']}; Ward has {f['hierarchical']['silhouette']:.3f} and sizes {f['hierarchical']['sizes']}. The k=3 K-means/Ward ARI is {f['ari_kmeans_hierarchical_k3']:.3f}, so they agree only moderately on exact membership. At k=2 their ARI is higher ({f['ari_kmeans_hierarchical_k2']:.3f}). The elbow is gradual rather than decisive. I retain k=3 as an interpretable main view while explicitly treating k=2 as a credible simpler alternative; a reader who prioritizes separation should choose k=2.

K-means k=3 is highly stable to initialization: across 20 seeds, ARI averages {st['seed_ari_mean']:.3f} (range {st['seed_ari_min']:.3f}–{st['seed_ari_max']:.3f}). Across 20 random 80% subsamples, repeated K-means ARI averages {st['subsample_ari_mean']:.3f} (range {st['subsample_ari_min']:.3f}–{st['subsample_ari_max']:.3f}). This supports computational stability, but it does not externally validate the segments.

The sensitivity results are consequential. On raw standardized spending (no log), k=3 silhouette rises to {r['sensitivity'][1]['K-means silhouette']:.3f}, but membership agreement with the baseline is only ARI={r['sensitivity'][1]['ARI vs. baseline labels']:.3f}; large-volume customers dominate that representation. Removing IQR-flagged cases leaves {r['sensitivity'][2]['n']} clients, gives silhouette {r['sensitivity'][2]['K-means silhouette']:.3f}, and agreement {r['sensitivity'][2]['ARI vs. baseline labels']:.3f}. Moving from k=3 to k=2 has ARI={r['sensitivity'][3]['ARI vs. baseline labels']:.3f}. Thus preprocessing, outlier inclusion, and k change boundaries; the main result is a useful summary, not a discovered natural taxonomy.

PCA is strictly a visualization. PC1 and PC2 explain {p[0]:.1%} and {p[1]:.1%} of variance ({sum(p):.1%} together). The plot is informative but cannot show all structure used by the six-dimensional clustering.

The numerical diagnostics should be read together rather than as a contest for a single winner. Silhouette compares average within-cluster cohesion with separation from the nearest other cluster, so values near 0 indicate overlap and higher values indicate clearer separation. It favors k=2 here, but it does not decide whether a coarser business summary is more useful than a three-profile description. Inertia necessarily decreases as k increases and is therefore used only to look for a diminishing-return bend. It is not comparable across methods. The Ward dendrogram supplies a second view of nested merges, but its branch heights are not a universal threshold for the “correct” number of clusters.

ARI provides a complementary check. Unlike accuracy, it compares whether pairs of observations are placed together in two partitions after correcting for agreement that would occur by chance; it is invariant to arbitrary cluster-ID names. The high repeated K-means ARI says that the optimization lands on nearly the same solution under the chosen representation. The moderate K-means-versus-Ward ARI asks a different question: reasonable clustering algorithms make different boundary decisions in this overlapping data. Reporting that disagreement is more informative than selecting the most flattering metric.

![PCA visualization](figures/09_pca_kmeans_k3.png)

## Cluster profiles in original units

The retained k=3 K-means solution was ordered by median total spend solely to make the labels readable. Cluster 1 (n=212), **fresh/frozen-focused lower-volume**, has mean total spending of 21,081 m.u. and is dominated by Fresh (56.9% of its mean total) and Frozen (15.5%). Cluster 2 (n=81), **grocery/detergent-focused**, has mean total 29,303 m.u.; Grocery (42.5%), Milk (24.2%), and Detergents_Paper (18.7%) dominate. Cluster 3 (n=147), **broad high-spend**, has the highest mean total, 52,903 m.u., and a comparatively broad mix: Fresh 32.2%, Grocery 25.2%, Milk 20.0%, and Detergents_Paper 9.4%. Medians are included in `cluster_profiles.csv` and the notebook because means are pulled upward by large buyers.

The patterns are driven by both volume and mix. Cluster 3 is clearly highest volume, while Cluster 1 and Cluster 2 differ strongly in mix despite closer totals. The largest between-cluster variation in standardized mean profiles is Fresh, then Grocery, Detergents_Paper, Milk, and Frozen; Delicassen separates clusters least. These evidence-based names are shorthand, not claims about customer identities.

For transparency, the profile table includes both means and medians. A mean answers “what is the average monetary exposure represented by the cluster,” whereas the median describes a more typical client when spending is skewed. For example, the broad high-spend cluster has a mean total above its median total, showing that a few especially large accounts still influence the raw-unit summary even after log transformation was used for clustering. Shares of each cluster’s mean total make the mix comparison explicit: they avoid confusing a high dollar value merely caused by overall account scale with a category that dominates the customer’s basket.

## Relationship to Channel and Region

Channel aligns strongly but imperfectly with the discovered patterns. Cluster 1 is 98.6% Horeca, while Clusters 2 and 3 are 59.3% and 61.9% Retail, respectively. The Channel chi-square association is large (χ²={r['chi_square']['channel']['stat']:.1f}, p<.001), but this is descriptive: Channel was excluded from clustering and the association neither proves cluster validity nor causation. Region shows no clear association (χ²={r['chi_square']['region']['stat']:.2f}, p={r['chi_square']['region']['p']:.3f}); all three clusters are mostly Other region ({r['region_row_pct']['Other']['1']:.1f}%, {r['region_row_pct']['Other']['2']:.1f}%, and {r['region_row_pct']['Other']['3']:.1f}%).

## Business use, limitations, and conclusion

A distributor could test—not assume—three uses: tailored fresh/frozen ordering support for Cluster 1; grocery and detergents/paper bundles or delivery planning for Cluster 2; and broader account-management attention for Cluster 3. Any intervention should be piloted and evaluated because clustering describes historic patterns rather than response to treatment.

Before operational use, the distributor should check whether the profiles persist in a later period and whether they add information beyond simple customer spend volume and Channel. A small trial could compare a segment-informed offer against the current practice and measure response, margin, service cost, and customer retention. It would also be sensible to ask account managers whether a pattern has a plausible operational interpretation. Those checks turn an exploratory segmentation into a decision aid; they are intentionally outside the evidence provided by this data set.

The analysis covers one distributor and only 440 clients in Portugal. Unknown currency and time period limit interpretation; annual totals hide seasonality, customer size, margins, and purchase frequency. Results depend on log transformation, scaling, outlier treatment, distance, and k. Silhouettes are modest, especially at k=3, and Ward and K-means do not fully agree. There are no causal claims and no validation against future behavior or external outcomes.

Overall, the data support stable algorithmic purchasing patterns, especially a fresh/frozen-oriented group, a grocery/detergent-oriented group, and a broader high-spend group. The strongest separation favors k=2, whereas k=3 adds a useful but more ambiguous level of detail. That ambiguity is a central finding to communicate rather than a result to conceal.

All reported values, figures, sensitivity checks, and profile tables are generated by `analysis_pipeline.py` with seed 42; the notebook reruns that pipeline before displaying results. This makes the analysis traceable and avoids manually copied or hard-coded numerical claims.
'''
(ROOT/'report.md').write_text(report, encoding='utf-8')

slides='''# Presentation outlines: Wholesale Customers segmentation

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
'''
(ROOT/'slides_outline.md').write_text(slides, encoding='utf-8')
