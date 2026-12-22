"""Pokretanje: python kosarka_domaci1.py (putanja ne zavisi od radnog foldera)."""
from pathlib import Path
import hashlib
import json
import textwrap
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

BASE = Path(__file__).resolve().parent.parent
OUT = BASE / '03_Rezultati/Tabele'
GRAF = OUT.parent / 'Grafikoni'
FEATURES = ['player_height', 'player_weight', 'age', 'pts', 'ast']
TARGET = 'reb'
LABELS = ['Visina (cm)', 'Težina (kg)', 'Godine', 'Poeni / utakmica',
          'Asistencije / utakmica', 'Skokovi / utakmica']


def save_plot(fig, name):
    fig.tight_layout()
    fig.savefig(GRAF / f'{name}.png', dpi=160, bbox_inches='tight')
    plt.close(fig)


def load_data():
    OUT.mkdir(parents=True, exist_ok=True)
    GRAF.mkdir(exist_ok=True)
    raw = pd.read_csv(BASE / '01_Podaci/all_seasons.csv')
    required = ['player_name', 'season', 'gp', *FEATURES, TARGET]
    if not set(required).issubset(raw.columns):
        raise ValueError('Nedostaju zahtevane kolone.')
    # Sezona je izabrana pre modeliranja, bez gledanja test rezultata.
    season = max(raw.season.unique(), key=lambda x: int(x[:4]))
    data = raw.loc[raw.season.eq(season), required].copy()
    if data.player_name.isna().any() or data.player_name.duplicated().any():
        raise ValueError('Potrebna ručna provera identiteta i duplikata igrača.')
    numeric = ['gp', *FEATURES, TARGET]
    converted = data[numeric].apply(pd.to_numeric, errors='coerce')
    quality = pd.DataFrame({'nedostajuce': data[numeric].isna().sum(),
                            'nenumericke': (data[numeric].notna() & converted.isna()).sum(),
                            'beskonacne': np.isinf(converted).sum()})
    quality.to_csv(OUT / 'kvalitet_podataka.csv', encoding='utf-8-sig')
    if quality.to_numpy().sum() or (converted[['gp', 'age', 'player_height', 'player_weight']] <= 0).any().any() or (converted[['pts', 'ast', 'reb']] < 0).any().any():
        raise ValueError('Neispravne vrednosti zahtevaju ručnu proveru.')
    data[numeric] = converted
    data.to_csv(BASE / '01_Podaci/nba_izabrana_sezona.csv', index=False, encoding='utf-8-sig')
    data[numeric].describe().to_csv(OUT / 'deskriptivna_statistika.csv')
    print(f'Izvorni skup: {raw.shape}; sezona {season}: {len(data)} igrača.')
    print(f'Igrači sa manje od 20 nastupa: {int(data.gp.lt(20).sum())}; zadržani su svi igrači.')
    return data, season


def explore(train):
    # EDA samo na treningu; test nije korišćen za izbor ulaza ili modela.
    cols = FEATURES + [TARGET]
    corr = train[cols].corr()
    corr.to_csv(OUT / 'korelacije_trening.csv')
    fig, ax = plt.subplots(figsize=(9, 7))
    im = ax.imshow(corr, vmin=-1, vmax=1, cmap='coolwarm')
    ax.set_xticks(range(6), LABELS, rotation=35, ha='right')
    ax.set_yticks(range(6), LABELS)
    for i in range(6):
        for j in range(6):
            ax.text(j, i, f'{corr.iloc[i,j]:.2f}', ha='center', va='center')
    fig.colorbar(im, ax=ax, label='Pearson r')
    ax.set_title('Korelacije na trening skupu')
    save_plot(fig, 'korelaciona_matrica')
    fig, axes = plt.subplots(2, 3, figsize=(12, 7))
    for ax, col, label in zip(axes.flat, cols, LABELS):
        ax.hist(train[col], bins=25, edgecolor='white', color='#187e9b')
        ax.set(xlabel=label, ylabel='Broj igrača')
    save_plot(fig, 'distribucije_trening')
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, col, label in zip(axes, ['player_height', 'pts'], [LABELS[0], LABELS[3]]):
        ax.scatter(train[col], train[TARGET], alpha=.6, s=20)
        ax.set(xlabel=label, ylabel=LABELS[-1])
    save_plot(fig, 'odnosi_sa_ciljem_trening')
    return corr


def train_models(data):
    train, test = train_test_split(data, test_size=.2, random_state=42)
    assert set(train.player_name).isdisjoint(test.player_name)
    corr = explore(train)
    X, y = train[FEATURES], train[TARGET]
    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    candidates = {'Prosek': DummyRegressor(), 'LinearRegression': LinearRegression()}
    cv_rows = []
    for name, model in candidates.items():
        scores = -cross_val_score(model, X, y, cv=cv, scoring='neg_root_mean_squared_error')
        cv_rows.append({'model': name, 'CV_RMSE': scores.mean(), 'CV_std': scores.std(), 'alpha': np.nan})
        model.fit(X, y)
    search = GridSearchCV(make_pipeline(StandardScaler(), Ridge()),
                          {'ridge__alpha': np.logspace(-4, 4, 33)}, cv=cv,
                          scoring='neg_root_mean_squared_error')
    search.fit(X, y)
    candidates['Ridge'] = search.best_estimator_
    cv_rows.append({'model': 'Ridge', 'CV_RMSE': -search.best_score_,
                    'CV_std': search.cv_results_['std_test_score'][search.best_index_],
                    'alpha': search.best_params_['ridge__alpha']})
    cv_table = pd.DataFrame(cv_rows).set_index('model')
    # Model je odabran pre izračunavanja test metrika.
    best = cv_table.CV_RMSE.idxmin()
    cv_table.to_csv(OUT / 'unakrsna_validacija.csv')
    pd.DataFrame(search.cv_results_).to_csv(OUT / 'ridge_pretraga.csv', index=False)
    rows = []
    predictions = test[['player_name', 'gp', TARGET]].rename(columns={TARGET: 'stvarno'}).copy()
    for name, model in candidates.items():
        for split, frame in [('trening', train), ('test', test)]:
            pred = model.predict(frame[FEATURES])
            mse = mean_squared_error(frame[TARGET], pred)
            rows.append({'model': name, 'skup': split,
                         'MAE': mean_absolute_error(frame[TARGET], pred),
                         'MSE': mse, 'RMSE': np.sqrt(mse),
                         'R2': r2_score(frame[TARGET], pred),
                         'negativne_predikcije': int((pred < 0).sum())})
            if split == 'test':
                predictions[name] = pred
    metrics = pd.DataFrame(rows).set_index(['model', 'skup'])
    metrics.to_csv(OUT / 'metrike.csv')
    predictions.to_csv(OUT / 'test_predikcije.csv', index_label='izvorni_red', encoding='utf-8-sig')
    split = pd.concat([train.assign(skup='trening'), test.assign(skup='test')])
    split[['player_name', 'skup']].sort_index().to_csv(OUT / 'podela_podataka.csv', index_label='izvorni_red')
    ols = candidates['LinearRegression']
    pd.Series([ols.intercept_, *ols.coef_], index=['intercept', *FEATURES], name='koeficijent').to_csv(OUT / 'ols_koeficijenti.csv')
    equation = f'reb = {ols.intercept_:.6f}' + ''.join(f' {v:+.6f}*{k}' for k, v in zip(FEATURES, ols.coef_))
    (OUT / 'regresiona_jednacina.txt').write_text(equation + '\nKoeficijenti su u originalnim jedinicama; samo prikaz je zaokružen.', encoding='utf-8')
    for name in ['LinearRegression', 'Ridge']:
        actual, pred = predictions.stvarno, predictions[name]
        res = actual - pred
        fig, axes = plt.subplots(1, 3, figsize=(14, 4))
        lo, hi = min(actual.min(), pred.min()), max(actual.max(), pred.max())
        axes[0].scatter(actual, pred, alpha=.6, s=22)
        axes[0].plot([lo, hi], [lo, hi], 'k--')
        axes[0].set(xlabel='Stvarni skokovi / utakmica', ylabel='Procenjeni skokovi / utakmica', title=name)
        axes[1].hist(res, bins=20, edgecolor='white')
        axes[1].set(xlabel='Rezidual (stvarno − procenjeno)', ylabel='Broj igrača')
        axes[2].scatter(pred, res, alpha=.6, s=22)
        axes[2].axhline(0, color='black', linestyle='--')
        axes[2].set(xlabel='Procenjeni skokovi / utakmica', ylabel='Rezidual')
        save_plot(fig, f'dijagnostika_{name}')
    # Nezavisno proveriti prijavljene metrike i potpunost podele.
    assert len(train) + len(test) == len(data)
    assert TARGET not in FEATURES
    for name in candidates:
        residual = predictions.stvarno - predictions[name]
        row = metrics.loc[(name, 'test')]
        assert np.isfinite(predictions[name]).all()
        assert np.isclose(row.MAE, residual.abs().mean())
        assert np.isclose(row.MSE, (residual ** 2).mean())
        assert np.isclose(row.RMSE ** 2, row.MSE)
        assert np.isclose(row.R2, 1 - (residual ** 2).sum() / ((predictions.stvarno - predictions.stvarno.mean()) ** 2).sum())
    print(cv_table.round(4).to_string())
    print(metrics.round(4).to_string())
    print('Samoprovera: uspešna. Model izabran prema trening CV:', best)
    return dict(metrics=metrics, cv=cv_table, best=best, corr=corr, equation=equation,
                n_train=len(train), n_test=len(test), predictions=predictions)


def write_report(data, season, result):
    m = result['metrics']; ols = m.loc[('LinearRegression', 'test')]
    ridge = m.loc[('Ridge', 'test')]; dummy = m.loc[('Prosek', 'test')]
    corr = result['corr'][TARGET]
    best = result['best']
    improvement = 100 * (1 - ols.RMSE / dummy.RMSE)
    pages = [
      ('Košarka: procena proseka skokova NBA igrača', [
       f'1. Podaci i cilj\nKorišćen je javni Kaggle skup NBA Players (Justinas), preuzet 14.12.2026. Original ima 12.844 zapisa. Izabrana je najnovija dostupna sezona {season}, sa {len(data)} igrača. Jedan red predstavlja jednog igrača u toj sezoni. Cilj reb je prosečan broj skokova po utakmici. Ulazi su visina (cm), težina (kg), godine, prosečni poeni i asistencije po utakmici. Ovo je procena sezonskog učinka iz podataka iste sezone, a ne prognoza buduće sezone.',
       f'2. Priprema i analiza\nU odabranim numeričkim kolonama nema praznih, nenumeričkih ni beskonačnih vrednosti; nema ponovljenih imena u izabranoj sezoni. Zadržano je svih {len(data)} igrača, uključujući {int(data.gp.lt(20).sum())} sa manje od 20 nastupa; njihovi proseci su manje stabilni. CSV indeks, ime i tim nisu prediktori. Ekstremni igrači nisu automatski uklanjani.',
       f'Korelacije su računate samo na trening delu. Pearson r sa skokovima iznosi: visina {corr.player_height:.3f}, težina {corr.player_weight:.3f}, godine {corr.age:.3f}, poeni {corr.pts:.3f}, asistencije {corr.ast:.3f}. To su povezanosti, bez zaključka o uzročnosti. Povezanost visine i težine može otežati zasebno tumačenje koeficijenata.',
       f'3. Modeliranje\nPodela je 80/20, random_state=42: {result["n_train"]} igrača za trening i {result["n_test"]} za test, bez preklapanja igrača. Pet ulaza unapred je zadato. Osnovni model je LinearRegression (OLS). Poređen je sa stalnim trening prosekom (DummyRegressor) i Ridge modelom. Ridge koristi StandardScaler unutar Pipeline-a i petostruke trening validacije; alpha se bira iz 33 vrednosti od 0,0001 do 10.000. Model se bira po CV RMSE pre pregleda testa. Najbolji prema tom kriterijumu: {best}.',
       'Izvor: https://www.kaggle.com/datasets/justinas/nba-players-data'
      ]),
      ('Rezultati, jednačina i ograničenja', [
       f'4. Rezultati na izdvojenom testu\nModel                         MAE       RMSE       R²\nTrening prosek             {dummy.MAE:.3f}      {dummy.RMSE:.3f}      {dummy.R2:.3f}\nLinearRegression          {ols.MAE:.3f}      {ols.RMSE:.3f}      {ols.R2:.3f}\nRidge                         {ridge.MAE:.3f}      {ridge.RMSE:.3f}      {ridge.R2:.3f}',
       f'MAE i RMSE izraženi su u skokovima po utakmici. OLS smanjuje RMSE za {improvement:.1f}% u odnosu na stalni trening prosek. Njegova prosečna apsolutna greška je {ols.MAE:.2f} skokova po utakmici. R²={ols.R2:.3f} opisuje poboljšanje prema varijaciji cilja u test skupu; nije procenat tačno pogođenih igrača.',
       '5. Regresiona jednačina (originalne jedinice)\n' + result['equation'] + '\nKoeficijenti su zaokruženi samo za prikaz. Svaki koeficijent opisuje promenu procene pri promeni jednog ulaza uz ostale nepromenjene. Koeficijenti različitih jedinica ne porede se direktno kao mere važnosti.',
       f'6. Dijagnostika i ograničenja\nU 03_Rezultati/Grafikoni/ su grafikoni stvarnih i procenjenih vrednosti, raspodele reziduala i reziduali prema proceni. Za OLS je broj negativnih test procena {int(ols.negativne_predikcije)}, a najveća apsolutna test greška {(result["predictions"].stvarno-result["predictions"].LinearRegression).abs().max():.2f}. Predikcije nisu odsecane na nulu pre evaluacije. Grafička dijagnostika ne dokazuje linearnost ili konstantnu varijansu.',
       'Nisu obuhvaćeni minutaža, pozicija i taktika, koji mogu uticati na skokove. Poeni i asistencije iste sezone nisu poznati pre njenog završetka. Rezultat važi za procenu izdvojenih igrača unutar izabrane sezone; za buduće sezone potrebna je vremenska validacija. Ridge ograničava koeficijente, ali ne rešava nelinearnost. CV rezultat najbolje alpha može biti optimističan zbog pretrage; test ostaje zasebna procena. Sačuvani CSV fajlovi omogućavaju proveru metrika i podele.'
      ])]
    full_text = '\n\n'.join(title + '\n\n' + '\n\n'.join(paragraphs) for title, paragraphs in pages)
    (BASE / '04_Dokumentacija/Izvestaj_za_predaju.txt').write_text(full_text, encoding='utf-8-sig')
    with PdfPages(BASE / '04_Dokumentacija/Izvestaj_za_predaju.pdf') as pdf:
        for number, (title, paragraphs) in enumerate(pages, 1):
            fig = plt.figure(figsize=(8.27, 11.69))
            fig.text(.08, .95, title, fontsize=14, weight='bold', va='top', color='#14536b')
            y = .90
            for paragraph in paragraphs:
                lines = []
                for line in paragraph.splitlines():
                    lines += textwrap.wrap(line, width=96, break_long_words=False) or ['']
                fig.text(.08, y, '\n'.join(lines), fontsize=9, va='top', linespacing=1.45)
                y -= len(lines) * .0155 + .025
            if y < .04:
                raise ValueError('Sadržaj izveštaja prelazi stranicu.')
            fig.text(.9, .035, str(number), fontsize=9)
            pdf.savefig(fig)
            plt.close(fig)
    summary = {'sezona': season, 'broj_igraca': len(data), 'trening': result['n_train'],
               'test': result['n_test'], 'izabran_model': best,
               'original_csv_sha256': hashlib.sha256((BASE/'01_Podaci/all_seasons.csv').read_bytes()).hexdigest(),
               'samoprovera': 'uspešna'}
    (OUT / 'rezime.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')


def main():
    data, season = load_data()
    result = train_models(data)
    write_report(data, season, result)
    print('Rezultati:', OUT)
    return result


if __name__ == '__main__':
    main()
