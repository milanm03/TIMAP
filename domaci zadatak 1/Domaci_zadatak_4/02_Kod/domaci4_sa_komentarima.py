# Komentarisana verzija koristi isti postupak i rezultate kao glavna skripta.
# %% 1. Učitavanje podataka i priprema izlaznih foldera
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.linear_model import LogisticRegression
from sklearn.base import clone
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, confusion_matrix, ConfusionMatrixDisplay,
                             RocCurveDisplay, PrecisionRecallDisplay)

root = Path(__file__).resolve().parents[1] if "__file__" in globals() else Path.cwd()
if root.name == "02_Kod":
    root = root.parent
tables = root / "03_Rezultati/Tabele"
plots = tables.parent / "Grafikoni"
for folder in [tables, plots]:
    folder.mkdir(parents=True, exist_ok=True)

def save_table(frame, name):
    frame.to_csv(tables / (name + ".csv"), encoding="utf-8-sig")

def save_plot(name):
    plt.tight_layout()
    plt.savefig(plots / (name + ".png"), dpi=155)
    plt.show()
    plt.close()

data = pd.read_csv(root / "01_Podaci/online_shoppers_intention.csv")
print(data.shape)
print(data.head(3).T)

# %% 2. Provera kvaliteta i raspodele klasa
quality = pd.DataFrame({"tip": data.dtypes, "nedostaje": data.isna().sum(),
                        "različitih": data.nunique()})
print(quality)
save_table(quality, "kvalitet")
save_table(data.describe().T, "statistika")
print("Identični redovi posle prvog pojavljivanja:", data.duplicated().sum())
assert not data.isna().any().any()
# Jednake zapise zadržavamo samo jednom da ne završe i u obuci i u testu.
df = data.drop_duplicates()
counts = pd.DataFrame({"Original": data.Revenue.value_counts(),
                       "Posle obrade": df.Revenue.value_counts()}).sort_index()
counts.index = ["Bez kupovine", "Kupovina"]
print(counts)
save_table(counts, "klase")
ax = counts["Posle obrade"].plot.barh(color=["#204262", "#008779"], figsize=(7, 2.5))
ax.bar_label(ax.containers[0], padding=4)
ax.set(xlim=(0, 11800), xlabel="Broj sesija", title="Ishod posete nakon obrade")
save_plot("klase")

# %% 3. Stratifikovana podela i transformacije unutar modela
X = df.drop(columns="Revenue")
y = df.Revenue.astype(int)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
print(pd.DataFrame({"Obuka": ytr.value_counts(), "Test": yte.value_counts()}))
# Brojevi regiona, pregledača i sistema predstavljaju oznake, bez prirodnog poretka.
cat = ["Month", "OperatingSystems", "Browser", "Region", "TrafficType", "VisitorType"]
num = X.columns.drop(cat + ["Weekend"])
prep = ColumnTransformer([("brojevi", StandardScaler(), num),
                          ("kategorije", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat),
                          ("vikend", "passthrough", ["Weekend"])])

# %% 4. Izbor parametara sva tri klasifikatora istom unakrsnom validacijom
# Sve transformacije uče se unutar svakog trening preklopa, bez pristupa testu.
# GaussianNB radi sa gustim numeričkim ulazom; one-hot kolone su aproksimacija
# njegove pretpostavke normalnosti. Uslovna nezavisnost atributa može biti naručena.
candidates = {
    "SVM": (SVC(kernel="rbf", cache_size=400),
            {"model__C": [1, 10], "model__class_weight": [None, "balanced"],
             "model__gamma": ["scale", 0.01]}),
    "Naivni Bajes": (GaussianNB(), {"model__var_smoothing": [1e-9, 1e-7, 1e-5]}),
    "Logistička regresija": (LogisticRegression(max_iter=2000, random_state=42),
                            {"model__C": [0.1, 1, 10],
                             "model__class_weight": [None, "balanced"]})
}
cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
models, validation, selection = {}, [], []
for name, (estimator, params) in candidates.items():
    pipeline = Pipeline([("priprema", clone(prep)), ("model", estimator)])
    search = GridSearchCV(pipeline, params, scoring="f1", cv=cv, n_jobs=1, error_score="raise")
    search.fit(Xtr, ytr)
    models[name] = search.best_estimator_
    result = pd.DataFrame(search.cv_results_)
    result.insert(0, "Klasifikator", name)
    validation.append(result)
    selection.append({"Klasifikator": name, "CV F1": search.best_score_,
                      "Parametri": str(search.best_params_)})
    print(name, search.best_params_, "CV F1:", search.best_score_)
save_table(pd.concat(validation, ignore_index=True), "validacija")
save_table(pd.DataFrame(selection).set_index("Klasifikator"), "izbor_modela")

# %% 5. Poređenje tri klasifikatora na istom izdvojenom test skupu
# Modeli su već ponovo obučeni na celom trening skupu kroz GridSearchCV.
def ranking_score(clf, X):
    if hasattr(clf, "decision_function"):
        return clf.decision_function(X)
    return clf.predict_proba(X)[:, 1]

scores = {}
pred = pd.DataFrame({"Stvarno": yte})
for name, clf in models.items():
    p = clf.predict(Xte)
    pred[name] = p
    scores[name] = [accuracy_score(yte, p), precision_score(yte, p), recall_score(yte, p),
                    f1_score(yte, p), roc_auc_score(yte, ranking_score(clf, Xte))]
metrics = pd.DataFrame.from_dict(scores, orient="index",
                                columns=["Tačnost", "Preciznost", "Odziv", "F1", "ROC AUC"])
print(metrics.round(4))
save_table(metrics, "metrike")
save_table(pred, "predikcije")
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for ax, name in zip(axes, models):
    cm = confusion_matrix(yte, pred[name])
    print(name, cm)
    ConfusionMatrixDisplay(cm, display_labels=["Bez kupovine", "Kupovina"]).plot(
        ax=ax, cmap="Blues", colorbar=False, values_format="d")
    ax.set(title=name, xlabel="Predviđeni ishod", ylabel="Stvarni ishod")
save_plot("matrice")

# %% 6. Ponašanje modela pri promeni praga odluke
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for name, clf in models.items():
    RocCurveDisplay.from_estimator(clf, Xte, yte, ax=axes[0], name=name)
    PrecisionRecallDisplay.from_estimator(clf, Xte, yte, ax=axes[1], name=name)
axes[0].set(title="ROC kriva", xlabel="Udeo lažno pozitivnih", ylabel="Odziv")
axes[1].set(title="Preciznost i odziv", xlabel="Odziv", ylabel="Preciznost")
save_plot("krive")

