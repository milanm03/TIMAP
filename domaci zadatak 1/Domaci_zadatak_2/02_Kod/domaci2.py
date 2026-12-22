# %% Učitavanje i provera
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import silhouette_score, adjusted_rand_score
from sklearn.decomposition import PCA
from scipy.cluster.hierarchy import linkage, dendrogram
from threadpoolctl import threadpool_limits

root = Path(__file__).resolve().parents[1] if "__file__" in globals() else Path.cwd()
if root.name == "02_Kod":
    root = root.parent
tables = root / "03_Rezultati/Tabele"
plots = root / "03_Rezultati/Grafikoni"
for directory in (tables, plots):
    directory.mkdir(parents=True, exist_ok=True)

def save(name):
    plt.tight_layout()
    plt.savefig(plots / (name + ".png"), dpi=160, bbox_inches="tight")
    if "__file__" not in globals():
        plt.show()
    plt.close()

raw = pd.read_csv(root / "01_Podaci/all_seasons.csv")
season = raw.loc[raw.season == "2022-23"]
data = season.loc[season.gp >= 30].copy().reset_index(drop=True)
features = ["pts","reb","ast","usg_pct","ts_pct","oreb_pct","dreb_pct","ast_pct"]
values = data[features]
print(len(raw), len(season), len(data), data.player_name.duplicated().sum(), values.isna().sum().sum())
assert data.player_name.is_unique and np.isfinite(values.to_numpy()).all()
print(values.describe().round(3))
values.describe().to_csv(tables/"statistika.csv")

# %% Zavisnosti između atributa
corr = values.corr()
corr.to_csv(tables/"korelacije.csv")
print(corr.round(2))
plt.figure(figsize=(8,6))
plt.imshow(corr, cmap="RdBu", vmin=-1, vmax=1)
plt.xticks(range(8), features, rotation=30)
plt.yticks(range(8), features)
for i,j in np.ndindex(8,8):
    plt.text(j,i,f"{corr.iloc[i,j]:.2f}",ha="center",va="center",
             color="white" if abs(corr.iloc[i,j])>.55 else "black")
plt.title("Pirsonova korelacija")
save("korelacije")

# %% Poređenje broja grupa na standardizovanim podacima
X = StandardScaler().fit_transform(values)
models, rows = {}, []
with threadpool_limits(limits=1):
    for k in range(2,11):
        km = KMeans(n_clusters=k, n_init=40, random_state=42).fit(X)
        ward = AgglomerativeClustering(n_clusters=k, linkage="ward").fit(X)
        models[k] = (km.labels_, ward.labels_)
        rows.append([k, km.inertia_, silhouette_score(X,km.labels_), silhouette_score(X,ward.labels_)])
scores = pd.DataFrame(rows,columns=["k","Inercija","KMeans","Ward"]).set_index("k")
print(scores.round(4))
scores.to_csv(tables/"metrike.csv")
fig,ax = plt.subplots(1,2,figsize=(10,3.5))
scores.Inercija.plot(ax=ax[0],marker="o",title="Metoda lakta",ylabel="Inercija")
scores[["KMeans","Ward"]].plot(ax=ax[1],marker="o",title="Prosečna silueta")
save("izbor_k")

# %% Profili u izvornim jedinicama i poređenje podela
players = data[["player_name","team_abbreviation","gp"]+features].copy()
methods = ["KMeans","Ward"]
for k in (2,3):
    for method,labels in zip(methods,models[k]):
        # Numeracija po rastućem proseku poena radi čitljivosti
        order = values.pts.groupby(labels).mean().sort_values().index
        col = method+str(k)
        players[col] = order.get_indexer(labels)+1
        groups = values.groupby(players[col])
        profile = groups.mean()
        profile.insert(0,"n",groups.size())
        print(profile.round(3).to_string())
        profile.to_csv(tables/(col+".csv"))
    cross = pd.crosstab(players["KMeans"+str(k)],players["Ward"+str(k)])
    print(cross, "ARI",adjusted_rand_score(*models[k]))
    cross.to_csv(tables/f"presek{k}.csv")
players.to_csv(tables/"igraci.csv",index=False,encoding="utf-8-sig")
print(players[players.player_name.str.contains("Joki|Don.i|Stephen Curry|LeBron James")].to_string())

# %% Projekcija za prikaz i zavisnosti u originalnim jedinicama
pca = PCA(n_components=2)
xy = pca.fit_transform(X)
print("PCA",pca.explained_variance_ratio_)
for k in (2,3):
    for name,x,y,xl,yl in [
        ("PCA",*xy.T,"PC1","PC2"),
        ("napad",values.usg_pct*100,values.pts,"Udeo u napadu (%)","Poeni po utakmici"),
        ("skok",values.reb,values.ast,"Skokovi po utakmici","Asistencije po utakmici")]:
        fig,axes = plt.subplots(1,2,figsize=(10,3.8),sharex=True,sharey=True)
        for ax,method in zip(axes,methods):
            for g,color in enumerate(["#2676ad","#e67b24","#00856e"][:k],1):
                mask = players[method+str(k)]==g
                ax.scatter(x[mask],y[mask],color=color,s=16,alpha=.75,label=f"G{g}")
            ax.set(title=method+"   /   k = "+str(k),xlabel=xl)
            ax.legend(ncol=k,fontsize=8)
        axes[0].set_ylabel(yl)
        save(name+str(k))

# %% Stablo nad svih 405 igrača, sa sažetim donjim granama
plt.figure(figsize=(11,4))
dendrogram(linkage(X,method="ward"),truncate_mode="lastp",p=20,leaf_rotation=90)
plt.ylabel("Visina spajanja")
plt.title("Ward • poslednjih 20 podstabala (broj igrača u zagradi)")
save("dendrogram")
