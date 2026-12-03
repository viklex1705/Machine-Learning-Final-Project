"""Reproducible analysis for the Wholesale Customers clustering project."""
from pathlib import Path
import os
import json, random, sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.cluster.hierarchy import linkage, dendrogram, fcluster
from scipy.stats import chi2_contingency
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, adjusted_rand_score
from sklearn.preprocessing import StandardScaler

SEED = 42
random.seed(SEED); np.random.seed(SEED)
sns.set_theme(style="whitegrid", context="notebook")
ROOT = Path(__file__).resolve().parent
FIG = ROOT / "figures"; FIG.mkdir(exist_ok=True)
SPEND = ["Fresh", "Milk", "Grocery", "Frozen", "Detergents_Paper", "Delicassen"]

def save(name):
    plt.tight_layout(); plt.savefig(FIG / name, dpi=180, bbox_inches="tight"); plt.close()

def model_labels(X, k, seed=SEED):
    km = KMeans(n_clusters=k, random_state=seed, n_init=30).fit(X)
    z = linkage(X, method="ward", metric="euclidean")
    hier = fcluster(z, t=k, criterion="maxclust") - 1
    return km.labels_, hier, km, z

def sizes(labels): return [int(x) for x in np.bincount(labels)]

def pct_table(tab): return (tab.div(tab.sum(axis=1), axis=0)*100).round(1)

def main():
    df = pd.read_csv(ROOT / "Wholesale customers data.csv")
    df["Channel"] = df["Channel"].astype("category")
    df["Region"] = df["Region"].astype("category")
    df["Channel_label"] = df["Channel"].map({1:"Horeca",2:"Retail"}).astype("category")
    df["Region_label"] = df["Region"].map({1:"Lisbon",2:"Oporto",3:"Other"}).astype("category")
    raw = df[SPEND].copy(); log = np.log1p(raw); X = StandardScaler().fit_transform(log)
    outlier_bounds = {}
    flags = pd.DataFrame(index=df.index)
    for col in SPEND:
        q1,q3 = log[col].quantile([.25,.75]); iqr=q3-q1
        outlier_bounds[col]=[float(q1-1.5*iqr),float(q3+1.5*iqr)]
        flags[col]=(log[col] < q1-1.5*iqr) | (log[col] > q3+1.5*iqr)
    any_outlier=flags.any(axis=1)
    # Regenerate all visual exploration figures unless a fast rerun finds them already present.
    early = [FIG/f"{i:02d}_{n}.png" for i,n in [(1,"raw_histograms"),(2,"log_histograms"),(3,"raw_boxplots"),(4,"correlation_heatmaps"),(5,"pairplot_subset"),(6,"spending_by_categories")]]
    if not (os.environ.get("FAST_RERUN") == "1" and all(x.exists() for x in early)):
        fig, axes=plt.subplots(2,3,figsize=(14,7))
        for ax,c in zip(axes.flat,SPEND): sns.histplot(raw[c], bins=30, ax=ax, color="#4c78a8"); ax.set_title(f"Raw {c}"); ax.set_xlabel("m.u.")
        save("01_raw_histograms.png")
        fig, axes=plt.subplots(2,3,figsize=(14,7))
        for ax,c in zip(axes.flat,SPEND): sns.histplot(log[c], bins=30, ax=ax, color="#59a14f"); ax.set_title(f"log1p {c}"); ax.set_xlabel("log(1 + m.u.)")
        save("02_log_histograms.png")
        plt.figure(figsize=(12,5)); sns.boxplot(data=raw); plt.yscale("symlog"); plt.xticks(rotation=25); plt.title("Raw spending: outliers are visible (symlog y-axis)"); plt.ylabel("m.u. (symlog)"); save("03_raw_boxplots.png")
        fig,axes=plt.subplots(1,2,figsize=(15,6)); sns.heatmap(raw.corr(),annot=True,fmt=".2f",cmap="vlag",center=0,ax=axes[0]); axes[0].set_title("Raw spending correlations"); sns.heatmap(log.corr(),annot=True,fmt=".2f",cmap="vlag",center=0,ax=axes[1]); axes[1].set_title("log1p spending correlations"); save("04_correlation_heatmaps.png")
        pair = sns.pairplot(pd.concat([log[["Fresh","Milk","Grocery","Detergents_Paper"]],df["Channel_label"]],axis=1), hue="Channel_label", corner=True, plot_kws={"alpha":.55,"s":18}); pair.fig.suptitle("Selected log1p spending relationships by Channel",y=1.02); pair.savefig(FIG/"05_pairplot_subset.png",dpi=160,bbox_inches="tight"); plt.close("all")
        fig,axes=plt.subplots(1,2,figsize=(16,6)); sns.boxplot(data=pd.melt(pd.concat([raw,df["Channel_label"]],axis=1),id_vars="Channel_label",var_name="Category",value_name="m.u."),x="Category",y="m.u.",hue="Channel_label",ax=axes[0]); axes[0].set_yscale("symlog"); axes[0].tick_params(axis="x",rotation=30); axes[0].set_title("Raw spending by Channel (descriptive)"); sns.boxplot(data=pd.melt(pd.concat([raw,df["Region_label"]],axis=1),id_vars="Region_label",var_name="Category",value_name="m.u."),x="Category",y="m.u.",hue="Region_label",ax=axes[1]); axes[1].set_yscale("symlog"); axes[1].tick_params(axis="x",rotation=30); axes[1].set_title("Raw spending by Region (descriptive)"); save("06_spending_by_categories.png")
    # Selection diagnostics.
    rows=[]; label_cache={}; z_full=linkage(X,method="ward",metric="euclidean")
    for k in range(2,9):
        km_lab, hi_lab, km,_=model_labels(X,k)
        label_cache[k]=(km_lab,hi_lab)
        rows.append({"k":k,"kmeans_inertia":float(km.inertia_),"kmeans_silhouette":float(silhouette_score(X,km_lab,metric="euclidean")),"hierarchical_silhouette":float(silhouette_score(X,hi_lab,metric="euclidean")),"kmeans_sizes":sizes(km_lab),"hierarchical_sizes":sizes(hi_lab)})
    selection=pd.DataFrame(rows)
    fig,axes=plt.subplots(1,2,figsize=(13,5))
    axes[0].plot(selection.k,selection.kmeans_inertia,marker="o"); axes[0].set(title="K-means elbow",xlabel="k",ylabel="Inertia")
    axes[1].plot(selection.k,selection.kmeans_silhouette,marker="o",label="K-means"); axes[1].plot(selection.k,selection.hierarchical_silhouette,marker="o",label="Ward hierarchical"); axes[1].set(title="Comparable Euclidean silhouette scores",xlabel="k",ylabel="Silhouette score"); axes[1].legend()
    save("07_k_selection.png")
    plt.figure(figsize=(16,6)); dendrogram(z_full,truncate_mode="lastp",p=30,leaf_rotation=90,leaf_font_size=8,show_contracted=True); plt.title("Ward hierarchical dendrogram (last 30 merged clusters)"); plt.xlabel("Cluster / observations"); plt.ylabel("Ward linkage distance"); save("08_dendrogram.png")
    # Choose k=3: strongest Kmeans silhouette among usable profiles while k2 is coarse.
    k=3; alt=2; km_lab,hi_lab,km,_=model_labels(X,k); akm,ahi,akm_model,_=model_labels(X,alt)
    final={}
    for name,labs in [("kmeans",km_lab),("hierarchical",hi_lab),("kmeans_k2",akm),("hierarchical_k2",ahi)]:
        final[name]={"silhouette":float(silhouette_score(X,labs)),"sizes":sizes(labs)}
    final["ari_kmeans_hierarchical_k3"]=float(adjusted_rand_score(km_lab,hi_lab))
    final["ari_kmeans_hierarchical_k2"]=float(adjusted_rand_score(akm,ahi))
    # stability: labels matching enough via ARI permutation invariant.
    seed_aris=[]
    for s in range(20):
        lab=KMeans(n_clusters=k,random_state=s,n_init=30).fit_predict(X)
        seed_aris.append(float(adjusted_rand_score(km_lab,lab)))
    rng=np.random.default_rng(SEED); subsample_aris=[]
    for _ in range(20):
        ix=np.sort(rng.choice(len(X),size=int(.8*len(X)),replace=False))
        base=KMeans(n_clusters=k,random_state=SEED,n_init=30).fit_predict(X[ix])
        rerun=KMeans(n_clusters=k,random_state=int(rng.integers(0,100000)),n_init=30).fit_predict(X[ix])
        subsample_aris.append(float(adjusted_rand_score(base,rerun)))
    stability={"seed_ari_mean":float(np.mean(seed_aris)),"seed_ari_min":float(np.min(seed_aris)),"seed_ari_max":float(np.max(seed_aris)),"subsample_ari_mean":float(np.mean(subsample_aris)),"subsample_ari_min":float(np.min(subsample_aris)),"subsample_ari_max":float(np.max(subsample_aris))}
    pca=PCA(n_components=2,random_state=SEED).fit(X); pcs=pca.transform(X)
    plt.figure(figsize=(8,6)); sns.scatterplot(x=pcs[:,0],y=pcs[:,1],hue=[f"Cluster {i+1}" for i in km_lab],palette="deep",s=45,alpha=.8); plt.title("PCA visualization of K-means clusters (k=3)"); plt.xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.1%})"); plt.ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.1%})"); save("09_pca_kmeans_k3.png")
    # sensitivity
    X_raw=StandardScaler().fit_transform(raw)
    raw_lab=KMeans(n_clusters=k,random_state=SEED,n_init=30).fit_predict(X_raw)
    keep_ix=~any_outlier.to_numpy(); X_keep=X[keep_ix]
    keep_lab=KMeans(n_clusters=k,random_state=SEED,n_init=30).fit_predict(X_keep)
    sens=pd.DataFrame([
        ["Baseline: log1p + scale, all clients",len(X),k,float(silhouette_score(X,km_lab)),1.0],
        ["No log: scale raw spending, all clients",len(X),k,float(silhouette_score(X_raw,raw_lab)),float(adjusted_rand_score(km_lab,raw_lab))],
        ["Log1p + scale, IQR-flagged clients removed",int(keep_ix.sum()),k,float(silhouette_score(X_keep,keep_lab)),float(adjusted_rand_score(km_lab[keep_ix],keep_lab))],
        ["Baseline representation, alternative k=2",len(X),alt,float(silhouette_score(X,akm)),float(adjusted_rand_score(km_lab,akm))],
    ],columns=["Scenario","n","k","K-means silhouette","ARI vs. baseline labels"])
    # Interpretation reorder clusters by median total spend for sensible names.
    temp=raw.copy(); temp["cluster"]=km_lab; medtotal=temp.groupby("cluster")[SPEND].median().sum(axis=1).sort_values(); mapping={old:new for new,old in enumerate(medtotal.index)}; labs=np.array([mapping[x] for x in km_lab]); temp["cluster"]=labs+1
    profile_mean=temp.groupby("cluster")[SPEND].mean(); profile_median=temp.groupby("cluster")[SPEND].median(); totals=profile_mean.sum(axis=1)
    profile=pd.DataFrame({"n":temp.groupby("cluster").size(),"mean_total_spending":totals,"median_total_spending":profile_median.sum(axis=1)})
    for c in SPEND: profile[f"mean_{c}"]=profile_mean[c]; profile[f"median_{c}"]=profile_median[c]; profile[f"share_{c}"]=profile_mean[c]/totals
    # Differences standardized cluster means tell separating categories.
    sep=pd.DataFrame(X,columns=SPEND).assign(cluster=labs+1).groupby("cluster").mean().std().sort_values(ascending=False)
    channel=pd.crosstab(temp.cluster,df.Channel_label); region=pd.crosstab(temp.cluster,df.Region_label)
    chi_channel=chi2_contingency(channel); chi_region=chi2_contingency(region)
    result={
      "n":len(df),"columns":list(df.columns),"missing":df.isna().sum().to_dict(),"exact_duplicates":int(df.duplicated().sum()),"spending_duplicates":int(raw.duplicated().sum()),"channel_counts":df.Channel_label.value_counts().to_dict(),"region_counts":df.Region_label.value_counts().to_dict(),"zero_counts":(raw==0).sum().to_dict(),"summary":raw.describe().round(2).to_dict(),"skewness":raw.skew().round(3).to_dict(),"outlier_clients":int(any_outlier.sum()),"outlier_by_variable":flags.sum().astype(int).to_dict(),"outlier_bounds_log":outlier_bounds,"selection":rows,"final":final,"stability":stability,"pca_explained_variance":pca.explained_variance_ratio_.tolist(),"sensitivity":sens.to_dict(orient="records"),"profile":profile.round(3).to_dict(orient="index"),"separation_rank":sep.round(3).to_dict(),"channel_crosstab":channel.to_dict(),"channel_row_pct":pct_table(channel).to_dict(),"region_crosstab":region.to_dict(),"region_row_pct":pct_table(region).to_dict(),"chi_square":{"channel":{"stat":float(chi_channel.statistic),"p":float(chi_channel.pvalue)},"region":{"stat":float(chi_region.statistic),"p":float(chi_region.pvalue)}},"versions":{"python":sys.version.split()[0],"pandas":pd.__version__,"numpy":np.__version__,"matplotlib":matplotlib.__version__,"seaborn":sns.__version__,"scikit_learn":__import__('sklearn').__version__,"scipy":__import__('scipy').__version__}}
    (ROOT/"analysis_results.json").write_text(json.dumps(result,indent=2))
    selection.to_csv(ROOT/"k_selection_results.csv",index=False); sens.to_csv(ROOT/"sensitivity_results.csv",index=False); profile.to_csv(ROOT/"cluster_profiles.csv")
    print(json.dumps({"selection":rows,"final":final,"stability":stability,"pca":result["pca_explained_variance"],"outliers":result["outlier_clients"],"profile":result["profile"]},indent=2))
if __name__ == "__main__": main()
