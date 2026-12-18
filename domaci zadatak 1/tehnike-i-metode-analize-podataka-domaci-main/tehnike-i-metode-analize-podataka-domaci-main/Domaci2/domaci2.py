"""Segmentacija kupaca. Pokretanje: python Domaci2/domaci2.py."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

BASE = Path(__file__).resolve().parent
FEATURES = ["Age", "Annual Income ($)", "Spending Score (1-100)",
            "Work Experience", "Family Size"]
CATEGORIES = ["Gender", "Profession"]


def table(frame, name, output):
    frame.to_csv(output / f"{name}.csv", encoding="utf-8-sig")
    print(f"\n{name}:\n{frame.round(4).to_string()}")


def plot(fig, name, output, show):
    fig.tight_layout()
    fig.savefig(output / f"{name}.png", dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)


def prepare(output):
    output.mkdir(parents=True, exist_ok=True)
    raw = pd.read_csv(BASE / "Customers.csv").replace(r"^\s*$", np.nan, regex=True)
    required = ["CustomerID"] + FEATURES + CATEGORIES
    if set(required) - set(raw.columns):
        raise ValueError(f"Nedostaju kolone: {set(required) - set(raw.columns)}")
    print("Dimenzije:", raw.shape)
    table(pd.DataFrame({"tip": raw.dtypes.astype(str), "nedostajuce": raw.isna().sum(),
                        "razlicite_vrednosti": raw.nunique()}), "kvalitet_podataka", output)
    table(raw.describe(include="all"), "osnovna_statistika", output)
    duplicates = int(raw.duplicated().sum())
    table(pd.DataFrame({"redovi": [len(raw)], "kolone": [raw.shape[1]],
                        "potpuni_duplikati": [duplicates]}), "dimenzije_i_duplikati", output)
    # Isti zapis kupca se broji jednom; konfliktni ID zahteva proveru izvora.
    data = raw.drop_duplicates().copy()
    if data.CustomerID.isna().any() or data.CustomerID.duplicated().any():
        raise ValueError("Nedostajući ili konfliktni CustomerID; proverite izvor.")
    for column in FEATURES:
        data[column] = pd.to_numeric(data[column], errors="raise")
    if np.isinf(data[FEATURES].to_numpy()).any() or data[required].isna().all().any():
        raise ValueError("Beskonačne vrednosti ili potpuno prazna kolona.")
    if len(data) <= 10 or len(data[FEATURES].drop_duplicates()) <= 10:
        raise ValueError("Potrebno je više od 10 različitih zapisa za k=2..10.")
    pipeline = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    X = pipeline.fit_transform(data[FEATURES])
    clean = data.copy()
    clean[FEATURES] = pipeline[0].transform(data[FEATURES])
    clean[CATEGORIES] = SimpleImputer(strategy="most_frequent").fit_transform(data[CATEGORIES])
    note = (f"Uklonjeno potpunih duplikata: {duplicates}. Numeričke praznine: medijana; "
            "kategorijske: najčešća vrednost. CustomerID i kategorije nisu ulazi modela. "
            "Ekstremne vrednosti, uključujući uzrast 0 i prihod 0, zadržane su jer "
            "bez dodatnih metapodataka nisu dokaz greške. Celokupan skup služi "
            "eksplorativnoj segmentaciji; ne meri se generalizacija na nove kupce.")
    (output / "priprema.txt").write_text(note, encoding="utf-8")
    print(note)
    return clean, X, pipeline


def explore(data, output, show=False):
    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    for ax, column in zip(axes.flat, FEATURES):
        ax.hist(data[column], bins=25, edgecolor="white")
        ax.set(xlabel=column, ylabel="Broj kupaca")
    axes.flat[-1].axis("off")
    plot(fig, "distribucije", output, show)
    corr = data[FEATURES].corr()
    table(corr, "korelacije", output)
    fig, ax = plt.subplots(figsize=(9, 7))
    im = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(5), FEATURES, rotation=30, ha="right")
    ax.set_yticks(range(5), FEATURES)
    for i in range(5):
        for j in range(5):
            ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center")
    fig.colorbar(im, ax=ax, label="Pearson r")
    plot(fig, "korelaciona_matrica", output, show)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, x, y in zip(axes, [FEATURES[1], "Age"], [FEATURES[2], "Work Experience"]):
        ax.scatter(data[x], data[y], s=10, alpha=0.35)
        ax.set(xlabel=x, ylabel=y)
    plot(fig, "zavisnosti", output, show)


def fit_models(X, output, show=False):
    rows, models = [], {}
    for k in range(2, 11):
        km = KMeans(n_clusters=k, random_state=42, n_init=20).fit(X)
        ward = AgglomerativeClustering(n_clusters=k, linkage="ward").fit(X)
        models[("KMeans", k)] = km
        models[("Ward", k)] = ward
        rows.append({"k": k, "inercija": km.inertia_,
                     "KMeans_silhouette": silhouette_score(X, km.labels_),
                     "Ward_silhouette": silhouette_score(X, ward.labels_)})
    scores = pd.DataFrame(rows).set_index("k")
    table(scores, "izbor_k", output)
    # ponytail: geometrijsko koleno zavisi od opsega 2..10; za stabilnost proširiti opseg.
    x = np.linspace(0, 1, len(scores))
    y = (scores.inercija - scores.inercija.min()) / (scores.inercija.max() - scores.inercija.min())
    elbow = int(scores.index[np.argmax(1 - x - y.to_numpy())])
    best = scores.KMeans_silhouette.max()
    candidates = scores.index[scores.KMeans_silhouette >= best - 0.01]
    # Unapred definisana tolerancija: među sličnim silhouette rezultatima biramo blizinu kolenu.
    k_km = int(min(candidates, key=lambda k: (abs(k - elbow), k)))
    k_ward = int(scores.Ward_silhouette.idxmax())
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(scores.index, scores.inercija, "o-")
    axes[0].axvline(elbow, color="gray", linestyle=":", label=f"Koleno: {elbow}")
    axes[0].axvline(k_km, color="red", linestyle="--", label=f"Izabrano: {k_km}")
    axes[0].set(xlabel="k", ylabel="Inercija", title="Elbow kriva")
    axes[0].legend()
    for name in ["KMeans", "Ward"]:
        axes[1].plot(scores.index, scores[f"{name}_silhouette"], "o-", label=name)
    axes[1].set(xlabel="k", ylabel="Silhouette", title="Pun skup, euklidsko rastojanje")
    axes[1].legend()
    plot(fig, "elbow_i_silhouette", output, show)
    indices = np.random.default_rng(42).choice(len(X), min(300, len(X)), replace=False)
    fig, ax = plt.subplots(figsize=(13, 5))
    dendrogram(linkage(X[indices], method="ward", metric="euclidean"),
               truncate_mode="lastp", p=30, show_leaf_counts=True, ax=ax)
    ax.set(title=f"Ward dendrogram: slučajni uzorak n={len(indices)}, poslednjih 30 grana",
           xlabel="List / (broj kupaca u sažetoj grani)", ylabel="Visina spajanja")
    plot(fig, "dendrogram", output, show)
    sample = pd.DataFrame(X[indices], columns=FEATURES)
    table(pd.concat([pd.DataFrame(X, columns=FEATURES).mean().rename("pun_skup"),
                     sample.mean().rename("uzorak")], axis=1), "provera_uzorka", output)
    print("Uzorak je uniforman i reproduktivan, ali ne garantuje zastupljenost svake podgrupe. "
          "Dendrogram prikazuje uzorak; oba modela i sve silhouette mere koriste pun skup.")
    return {"KMeans": models[("KMeans", k_km)], "Ward": models[("Ward", k_ward)]}, scores, elbow


def profile(data, labels, name, output):
    grouped = data.assign(klaster=labels).groupby("klaster")
    counts = grouped.size().rename("broj")
    means = grouped[FEATURES].mean()
    medians = grouped[FEATURES].median()
    # Opisi su relativni prema globalnoj sredini, izvedeni tek iz profila.
    deviations = (means - data[FEATURES].mean()) / data[FEATURES].std(ddof=0).replace(0, 1)
    names = {}
    for cluster, row in deviations.iterrows():
        strongest = row.abs().nlargest(2).index
        names[cluster] = "; ".join(f"{'viši' if row[c] > 0 else 'niži'} {c}" for c in strongest)
    result = pd.concat([counts, pd.Series(names, name="opis"),
                        means.add_suffix("_srednja"), medians.add_suffix("_medijana")], axis=1)
    table(result, f"{name}_profili", output)
    for category in CATEGORIES:
        frequencies = pd.crosstab(pd.Series(labels, index=data.index, name="klaster"), data[category])
        table(frequencies, f"{name}_{category}_broj", output)
        table(frequencies.div(frequencies.sum(axis=1), axis=0), f"{name}_{category}_udeo", output)
    return result


def compare(data, X, models, scores, elbow, output, show=False):
    pca = PCA(n_components=2)
    projection = pca.fit_transform(X)
    table(pd.DataFrame({"objasnjena_varijansa": pca.explained_variance_ratio_}, index=["PC1", "PC2"]),
          "pca_varijansa", output)
    results, descriptions = [], []
    assignments = data.copy()
    for name, model in models.items():
        labels = model.labels_
        assignments[f"{name}_klaster"] = labels
        profiles = profile(data, labels, name, output)
        k = model.n_clusters
        results.append({"algoritam": name, "k": k, "silhouette": scores.loc[k, f"{name}_silhouette"],
                        "inercija": model.inertia_ if name == "KMeans" else np.nan,
                        "najmanji_klaster": profiles.broj.min(), "najveci_klaster": profiles.broj.max()})
        descriptions.append(f"\n{name}: " + " | ".join(
            f"klaster {i} (n={int(row.broj)}): {row.opis}" for i, row in profiles.iterrows()))
        fig, axes = plt.subplots(1, 2, figsize=(13, 5))
        for cluster in sorted(np.unique(labels)):
            mask = labels == cluster
            color = plt.get_cmap("tab10")(int(cluster))
            axes[0].scatter(data.loc[mask, FEATURES[1]], data.loc[mask, FEATURES[2]],
                            s=12, alpha=0.5, color=color, label=str(cluster))
            axes[1].scatter(projection[mask, 0], projection[mask, 1], s=12, alpha=0.5, color=color)
        axes[0].set(xlabel=FEATURES[1], ylabel=FEATURES[2], title=name)
        axes[0].legend(title="Klaster")
        axes[1].set(xlabel=f"PC1 ({pca.explained_variance_ratio_[0]:.1%})",
                    ylabel=f"PC2 ({pca.explained_variance_ratio_[1]:.1%})", title=f"{name}: PCA projekcija")
        plot(fig, f"{name}_vizuelizacije", output, show)
    assignments.to_csv(output / "kupci_sa_klasterima.csv", index=False, encoding="utf-8-sig")
    comparison = pd.DataFrame(results).set_index("algoritam")
    ari = adjusted_rand_score(models["KMeans"].labels_, models["Ward"].labels_)
    comparison["ARI_izmedju_podela"] = ari
    table(comparison, "poredjenje", output)
    km_k = models["KMeans"].n_clusters
    corr = data[FEATURES].corr()
    pairs = corr.where(np.triu(np.ones(corr.shape, dtype=bool), k=1)).stack()
    pair = pairs.abs().idxmax()
    conclusion = (
        f"Najizraženija linearna veza: {pair[0]} / {pair[1]}, r={pairs.loc[pair]:.3f}. "
        "Korelacija nije uzročnost.\n"
        f"K-Means: geometrijsko koleno k={elbow}, maksimum silhouette pri "
        f"k={scores.KMeans_silhouette.idxmax()}; izabrano k={km_k}. "
        "Pravilo: unutar 0.01 od najboljeg silhouette biramo k najbliži kolenu, "
        "a pri izjednačenju manji k radi jednostavnijeg tumačenja. "
        f"Inercija={models['KMeans'].inertia_:.2f}; silhouette="
        f"{comparison.loc['KMeans', 'silhouette']:.4f}. "
        "Koleno je heuristika, ne dokaz prirodnog broja grupa.\n"
        f"Ward: izabrano k={models['Ward'].n_clusters} prema najvećem silhouette "
        f"na punom skupu ({comparison.loc['Ward', 'silhouette']:.4f}).\n"
        f"Viši silhouette ima {comparison.silhouette.idxmax()}. ARI={ari:.4f} meri "
        "saglasnost podela, ne tačnost. Veličine i srednje/medijalne vrednosti "
        "treba posmatrati zajedno sa silhouette; kompaktna grupa nije nužno korisna poslovna grupa.\n"
        + ("Obe podele imaju silhouette ispod 0.25: grupe se znatno preklapaju; "
           "segmentaciju treba tumačiti oprezno.\n" if comparison.silhouette.max() < 0.25 else "")
        + f"PCA zadržava {pca.explained_variance_ratio_.sum():.1%} varijanse. "
        "Preklapanje u 2D ne opisuje potpuno rastojanja u pet dimenzija. "
        "Oznake klastera nisu rang niti ciljne klase.\n"
        "Interpretabilnost: sledeća imena opisuju dve najveće standardizovane razlike "
        "u odnosu na ceo skup, a ne apsolutno visoke/niske vrednosti. "
        "Više grupa daje detaljnije profile uz složenije tumačenje; "
        "pol i profesija služe samo naknadnom profilisanju.\n"
        + "\n".join(descriptions)
    )
    (output / "zakljucak.txt").write_text(conclusion, encoding="utf-8")
    print(conclusion)
    return comparison


def self_check(data, X, pipeline, models, comparison):
    """Mala izvršiva provera pripreme i rezultata, zajednička skripti i notebook-u."""
    assert list(pipeline.feature_names_in_) == FEATURES and "CustomerID" not in FEATURES
    assert X.shape == (len(data), 5) and np.isfinite(X).all()
    assert not data[FEATURES + CATEGORIES].isna().any().any()
    assert np.allclose(X.mean(axis=0), 0, atol=1e-10)
    for model in models.values():
        assert len(model.labels_) == len(data)
        assert len(np.unique(model.labels_)) == model.n_clusters
    assert comparison.silhouette.between(-1, 1).all()
    print("Provere su prošle.")


def main():
    output = BASE / "outputs"
    data, X, pipeline = prepare(output)
    explore(data, output)
    models, scores, elbow = fit_models(X, output)
    comparison = compare(data, X, models, scores, elbow, output)
    self_check(data, X, pipeline, models, comparison)


if __name__ == "__main__":
    main()
