# Wholesale Customers: Unsupervised Segmentation

An Introduction to Machine Learning final project investigating whether 440 wholesale-distributor customers can be grouped into meaningful, stable, and interpretable purchasing patterns.

> **Research question:** Can wholesale customers be grouped into meaningful, stable, interpretable segments based on their annual purchasing patterns across six product categories?

This is exploratory unsupervised learning. Cluster IDs are algorithmic patterns—not ground-truth customer categories—and no classification accuracy is reported.

## Key results

- Only six spending variables are clustered: `Fresh`, `Milk`, `Grocery`, `Frozen`, `Detergents_Paper`, and `Delicassen`.
- The data use `log1p` plus standardization before Euclidean-distance clustering.
- K-means and Ward hierarchical clustering are evaluated with comparable Euclidean silhouette scores on the same representation.
- K-means with **k=2** has the strongest silhouette score (0.290). The main **k=3** view (0.259) distinguishes fresh/frozen-focused lower-volume clients (n=212), grocery/detergent-focused clients (n=81), and broad high-spend clients (n=147).
- K-means is stable over seeds and subsamples, but memberships change with preprocessing, outlier removal, and k. The groups are descriptive patterns, not natural or causal customer types.

## Repository contents

| Path | Description |
| --- | --- |
| `final_project.ipynb` | Main reproducible notebook with explanations, analysis, tables, and figures. |
| `analysis_pipeline.py` | Deterministic analysis engine called by the notebook (`SEED = 42`). |
| `build_deliverables.py` | Regenerates the notebook, report, and presentation outline from computed results. |
| `analysis_results.json` | Machine-readable results used to generate written deliverables. |
| `report.md` | Final 3–4 page report draft. |
| `slides_outline.md` | Full 10–15 minute and short 5–7 minute presentation outlines. |
| `figures/` | Saved exploratory, model-selection, dendrogram, and PCA figures. |
| `cluster_profiles.csv` | Final k=3 profiles in original monetary units. |
| `k_selection_results.csv` | K-means/Ward diagnostics for k=2 through k=8. |
| `sensitivity_results.csv` | Preprocessing, outlier, and k sensitivity results. |
| `decisions_log.md` | Cleaning and modeling decisions with reasons. |
| `requirements.txt` | Exact Python package versions used. |
| `Wholesale customers data.csv` | UCI source data used in this analysis. |

## Reproduce the analysis

Requires Python 3.11 or a compatible Python version.

```bash
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python analysis_pipeline.py
```

Then open and run `final_project.ipynb` from top to bottom in Jupyter. Its first code cell reruns the deterministic pipeline and refreshes the output tables and figures.

## Method summary

- **Inputs:** only the six annual spending columns; `Channel` and `Region` are categorical descriptive variables used after clustering only.
- **Preprocessing:** `log1p` reduces right skew while retaining zeros; `StandardScaler` makes spending categories comparable in Euclidean distance.
- **Methods:** K-means (`random_state=42`, `n_init=30`) and hierarchical clustering (Ward linkage, Euclidean distance).
- **Evaluation:** inertia, comparable silhouette scores, cluster sizes, ARI agreement, stability, PCA visualization, and sensitivity checks.
- **Outliers:** log-scale IQR flags identify unusual large buyers, but all records remain in the main analysis because they are plausible customers; removal is evaluated as sensitivity analysis.

## Data source and attribution

Data: [UCI Machine Learning Repository — Wholesale Customers](https://archive.ics.uci.edu/dataset/292/wholesale+customers).

> Cardoso, M. (2013). *Wholesale customers* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5030X

The dataset is available under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Currency and collection period are unknown. This analysis cannot make causal claims or generalize beyond this distributor and period.

## Publishing note

The course-assignment PDF is ignored by Git because it is course material rather than a project artifact. Before making the repository public, choose a license for your own analysis code and writing if you want to permit reuse.
