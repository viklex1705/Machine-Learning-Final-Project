# Decisions log

- Used UCI Wholesale Customers CSV as supplied; each row is treated as one wholesale client.
- Preserved the source spelling `Delicassen` to match the CSV and assignment.
- Converted Channel and Region to categorical fields and added readable labels; preserved their original codes.
- Excluded Channel and Region from clustering because they are descriptive categorical metadata, not purchasing features.
- Retained all 440 records because there are no missing values or exact duplicate rows.
- Retained zeros because a recorded zero can mean no annual purchase, not missing data.
- Did not delete repeated spending profiles automatically because equal purchases do not prove duplicate customers.
- Flagged unusual values using IQR on log1p spending; retained them because large wholesale buyers are plausible, then assessed their impact in sensitivity analysis.
- Used log1p on the six spending variables to reduce right skew while retaining zero values.
- Standardized all six log-transformed features because Euclidean-distance methods are scale-sensitive.
- Fit preprocessing on all 440 rows because this is descriptive unsupervised learning, not a held-out prediction task.
- Compared K-means (`random_state=42`, `n_init=30`) with Ward hierarchical clustering using Euclidean distance.
- Computed both methods' silhouettes on identical log1p-standardized features with Euclidean distance for fair comparison.
- Reported k=3 as the main interpretable profile view but retained k=2 as a credible simpler alternative because it has the highest silhouette.
- Used ARI only to compare clusterings and stability; never treated cluster IDs as ground truth or reported classification accuracy.
- Used PCA only for two-dimensional visualization; all clustering remains in six standardized features.
- Described Channel/Region cross-tabs as post-clustering associations, not model inputs or validation labels.
