"""Analiza Airfoil Self-Noise: pokretanje `python Domaci1/domaci1.py`."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

BASE = Path(__file__).resolve().parent
FEATURES = ["f", "alpha", "c", "U_infinity", "delta"]
TARGET = "SSPL"


def save_table(table, name, output):
    table.to_csv(output / f"{name}.csv", index=True)
    print(f"\n{name}:\n{table.round(4).to_string()}")


def save_plot(fig, name, output, show):
    fig.tight_layout()
    fig.savefig(output / f"{name}.png", dpi=160, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)


def load_data(output):
    """Provera bez tihog brisanja ili imputacije neispravnih zapisa."""
    output.mkdir(parents=True, exist_ok=True)
    raw = pd.read_csv(BASE / "AirfoilSelfNoise.csv")
    if list(raw.columns) != FEATURES + [TARGET]:
        raise ValueError(f"Neočekivane kolone: {list(raw.columns)}")
    print("Dimenzije:", raw.shape)
    print(raw.head().to_string(index=False))
    raw.info()
    save_table(raw.describe(), "deskriptivna_statistika", output)
    data = raw.apply(pd.to_numeric, errors="coerce")
    impossible = pd.DataFrame(False, index=data.index, columns=data.columns)
    impossible[["f", "c", "U_infinity", "delta"]] = data[
        ["f", "c", "U_infinity", "delta"]
    ].le(0)
    # ponytail: samo široka fizička granica ugla; uži opseg zahteva metapodatke eksperimenta.
    impossible["alpha"] = data["alpha"].abs().gt(180)
    quality = pd.DataFrame({
        "izvorni_tip": raw.dtypes.astype(str),
        "nedostajuce": raw.isna().sum(),
        "nenumericke": (raw.notna() & data.isna()).sum(),
        "beskonacne": np.isinf(data).sum(),
        "nemoguce": impossible.sum(),
    })
    save_table(quality, "kvalitet_podataka", output)
    duplicates = int(data.duplicated().sum())
    note = (f"Potpuno duplirani redovi: {duplicates}. Duplikati se zadržavaju jer bez "
            "identifikatora merenja nije opravdano smatrati ih greškom. "
            "Proveravaju se pozitivne fizičke veličine i |alpha| <= 180. "
            "SSPL u dB nema univerzalnu granicu nula. Ekstremi se ne brišu automatski.")
    (output / "provera_podataka.txt").write_text(note, encoding="utf-8")
    print(note)
    if quality.iloc[:, 1:].to_numpy().sum():
        raise ValueError("Neispravni podaci: pogledajte kvalitet_podataka.csv; potrebna je ručna provera.")
    if len(data) < 10:
        raise ValueError("Premalo redova za podelu i petostruku unakrsnu validaciju.")
    return data


def explore(data, output, show=False):
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(data[TARGET], bins=30, edgecolor="white")
    ax.set(xlabel="SSPL (dB)", ylabel="Broj merenja", title="Distribucija cilja")
    save_plot(fig, "distribucija_cilja", output, show)
    fig, axes = plt.subplots(2, 3, figsize=(12, 7))
    for ax, feature in zip(axes.flat, FEATURES):
        ax.hist(data[feature], bins=25, edgecolor="white")
        ax.set(xlabel=feature, ylabel="Broj merenja")
    axes.flat[-1].axis("off")
    save_plot(fig, "distribucije_ulaza", output, show)
    corr = data.corr()
    save_table(corr, "korelacije", output)
    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(corr, vmin=-1, vmax=1, cmap="coolwarm")
    ax.set_xticks(range(len(corr)), corr.columns, rotation=35, ha="right")
    ax.set_yticks(range(len(corr)), corr.index)
    for row in range(len(corr)):
        for col in range(len(corr)):
            ax.text(col, row, f"{corr.iloc[row, col]:.3f}", ha="center", va="center")
    fig.colorbar(im, ax=ax, label="Pearson r")
    save_plot(fig, "korelaciona_matrica", output, show)
    # Unapred izabrani fizički atributi; EDA ne određuje ulaze niti izbor modela.
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, feature in zip(axes, ["f", "delta"]):
        ax.scatter(data[feature], data[TARGET], alpha=0.35, s=12)
        ax.set(xlabel=feature, ylabel="SSPL (dB)")
    save_plot(fig, "odnosi_sa_ciljem", output, show)


def train_models(data, output):
    X, y = data[FEATURES], data[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    baseline = LinearRegression()
    ols_scores = -cross_val_score(
        baseline, X_train, y_train, cv=cv, scoring="neg_root_mean_squared_error"
    )
    search = GridSearchCV(
        make_pipeline(StandardScaler(), Ridge()),
        {"ridge__alpha": np.logspace(-4, 4, 33)},
        scoring="neg_root_mean_squared_error", cv=cv,
    )
    search.fit(X_train, y_train)
    baseline.fit(X_train, y_train)
    models = {"LinearRegression": baseline, "Ridge": search.best_estimator_}
    cv_table = pd.DataFrame({
        "CV_RMSE": [ols_scores.mean(), -search.best_score_],
        "CV_std": [ols_scores.std(), search.cv_results_["std_test_score"][search.best_index_]],
        "alpha": [np.nan, search.best_params_["ridge__alpha"]],
    }, index=models)
    best = cv_table["CV_RMSE"].idxmin()
    save_table(cv_table, "unakrsna_validacija", output)
    pd.DataFrame(search.cv_results_)[
        ["param_ridge__alpha", "mean_test_score", "std_test_score", "rank_test_score"]
    ].rename(columns={"mean_test_score": "srednji_neg_RMSE", "std_test_score": "std_RMSE"}).to_csv(
        output / "ridge_pretraga.csv", index=False
    )
    print(f"Izbor pre evaluacije testa: {best}")
    coefficients = pd.DataFrame({"koeficijent": [baseline.intercept_, *baseline.coef_]},
                                index=["intercept", *FEATURES])
    save_table(coefficients, "ols_koeficijenti", output)
    equation = f"SSPL = {baseline.intercept_:.4f}" + "".join(
        f" {coef:+.4f} * {name}" for name, coef in zip(FEATURES, baseline.coef_)
    )
    print(equation)
    (output / "regresiona_jednacina.txt").write_text(
        equation + "\nOLS koeficijenti su u originalnim jedinicama; zaokruženi samo za prikaz.",
        encoding="utf-8",
    )
    rows = []
    predictions = pd.DataFrame({"stvarno": y_test})
    for name, model in models.items():
        for split, xx, yy in [("trening", X_train, y_train), ("test", X_test, y_test)]:
            pred = model.predict(xx)
            mse = mean_squared_error(yy, pred)
            rows.append({"model": name, "skup": split, "MAE": mean_absolute_error(yy, pred),
                         "MSE": mse, "RMSE": np.sqrt(mse), "R2": r2_score(yy, pred)})
            if split == "test":
                predictions[name] = pred
    metrics = pd.DataFrame(rows).set_index(["model", "skup"])
    save_table(metrics, "metrike", output)
    predictions.index.name = "red_u_csv"
    predictions.to_csv(output / "test_predikcije.csv")
    pd.concat([pd.Series("trening", index=X_train.index),
               pd.Series("test", index=X_test.index)]).sort_index().rename("skup").to_csv(
                   output / "podela_podataka.csv", index_label="red_u_csv")
    return {"models": models, "best": best, "cv": cv_table, "metrics": metrics,
            "predictions": predictions, "train_indices": X_train.index, "test_indices": X_test.index}


def diagnose(result, output, show=False):
    comments = []
    for name in result["models"]:
        actual = result["predictions"]["stvarno"]
        predicted = result["predictions"][name]
        residual = actual - predicted
        fig, axes = plt.subplots(1, 3, figsize=(15, 4))
        lo, hi = min(actual.min(), predicted.min()), max(actual.max(), predicted.max())
        axes[0].scatter(actual, predicted, alpha=0.5, s=16)
        axes[0].plot([lo, hi], [lo, hi], "k--")
        axes[0].set(xlabel="Stvarni SSPL", ylabel="Predviđeni SSPL", title=name)
        axes[1].hist(residual, bins=25, edgecolor="white")
        axes[1].axvline(0, color="black", linestyle="--")
        axes[1].set(xlabel="Rezidual (stvarno − predviđeno)", ylabel="Broj merenja")
        axes[2].scatter(predicted, residual, alpha=0.5, s=16)
        axes[2].axhline(0, color="black", linestyle="--")
        axes[2].set(xlabel="Predviđeni SSPL", ylabel="Rezidual")
        save_plot(fig, f"dijagnostika_{name}", output, show)
        bins = pd.qcut(predicted, q=5, duplicates="drop")
        grouped = pd.DataFrame({"predikcija": predicted, "rezidual": residual}).groupby(
            bins, observed=True
        ).agg(broj=("rezidual", "size"), srednja_predikcija=("predikcija", "mean"),
              srednji_rezidual=("rezidual", "mean"), std_reziduala=("rezidual", "std"))
        save_table(grouped, f"reziduali_po_intervalima_{name}", output)
        sd = residual.std(ddof=1)
        extremes = int(((residual - residual.mean()).abs() > 3 * sd).sum())
        ratio = grouped.std_reziduala.max() / grouped.std_reziduala.min()
        # ponytail: opisne heuristike nisu testovi pretpostavki; za formalnu analizu dodati testove.
        pattern = grouped.srednji_rezidual.abs().max() > 0.25 * sd
        comments.append(
            f"{name}: srednji rezidual {residual.mean():.4f} dB; "
            f"maksimalni |rezidual| {residual.abs().max():.4f} dB; "
            f"{extremes} reziduala udaljeno je više od 3 standardne devijacije od sredine. "
            f"Sredine reziduala po kvintilima predikcije "
            f"{'ukazuju na mogući sistematski obrazac' if pattern else 'ne pokazuju izražen obrazac po gruboj heuristici'} "
            f"(prag 0.25 SD). Odnos najvećeg i najmanjeg SD u intervalima je {ratio:.4f}; "
            f"{'to sugeriše nejednaku varijansu' if ratio > 1.5 else 'razlika varijansi nije izražena po pragu 1.5'}. "
            "Linearnost i konstantnost varijanse nisu dokazane; proveriti i grafikone."
        )
    best = result["best"]
    test = result["metrics"].loc[(best, "test")]
    summary = (
        f"Najbolji model prema trening CV RMSE: {best} "
        f"({result['cv'].loc[best, 'CV_RMSE']:.4f}). "
        f"Izdvojeni test: MAE={test.MAE:.4f}, MSE={test.MSE:.4f}, "
        f"RMSE={test.RMSE:.4f}, R²={test.R2:.4f}.\n\n"
        + "\n\n".join(comments)
        + "\n\nRidge koristi standardizaciju unutar svakog CV folda i ograničava veličinu "
        "koeficijenata; ne modeluje nelinearnost. OLS ostaje osnovni rezultat. "
        "Test nije korišćen za izbor modela ili alpha. CV rezultat izabrane alpha može biti "
        "optimističan zbog pretrage; test služi za nezavisnu procenu. Korelacije nisu uzročnost. "
        "Slučajna podela ne garantuje generalizaciju na nove uslove merenja, naročito ako postoje "
        "povezana merenja; za takav cilj potrebna je grupisana validacija. Ekstrapolacija je nepouzdana."
    )
    (output / "rezime.txt").write_text(summary, encoding="utf-8")
    print("\n" + summary)
    return summary


def self_check(data, result):
    """Najmanja izvršiva provera podele, cilja i prijavljenih metrika."""
    assert TARGET not in FEATURES
    assert set(result["train_indices"]).isdisjoint(result["test_indices"])
    assert len(result["train_indices"]) + len(result["test_indices"]) == len(data)
    assert len(result["test_indices"]) == int(np.ceil(0.2 * len(data)))
    assert result["best"] == result["cv"].CV_RMSE.idxmin()
    for name, model in result["models"].items():
        assert list(model.feature_names_in_) == FEATURES
        pred = result["predictions"][name]
        residual = result["predictions"].stvarno - pred
        row = result["metrics"].loc[(name, "test")]
        assert np.isfinite(pred).all()
        assert np.isclose(row.MAE, residual.abs().mean())
        assert np.isclose(row.MSE, (residual ** 2).mean())
        assert np.isclose(row.RMSE ** 2, row.MSE)
        assert np.isclose(row.R2, 1 - (residual ** 2).sum() /
                          ((result["predictions"].stvarno - result["predictions"].stvarno.mean()) ** 2).sum())
    print("Samoprovera: uspešna.")


def main():
    output = BASE / "outputs"
    data = load_data(output)
    explore(data, output)
    result = train_models(data, output)
    diagnose(result, output)
    self_check(data, result)
    return result


if __name__ == "__main__":
    main()
