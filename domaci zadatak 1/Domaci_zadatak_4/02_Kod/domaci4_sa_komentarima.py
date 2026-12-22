# ŠTA RADIMO U OVOM DOMAĆEM?
# Jedan red predstavlja jednu posetu internet prodavnici (sesiju). Znamo šta je posetilac
# radio i da li je na kraju kupio nešto. Učimo model da iz 17 obeležja posete prepozna ishod.
# Revenue ovde označava da li je bilo kupovine (1) ili nije (0). Iznos računa nam nije cilj.
# Ovo je nadgledano učenje jer u obuci imamo tačne odgovore. Zadatak je binarna klasifikacija
# jer postoje dva moguća ishoda. Na novim primerima sakrijemo odgovore od modela, pa uporedimo
# njegove odluke sa stvarnim ishodima.
# Za odbranu zapamti pitanje koje vodi analizu. Ako model uvek kaže „bez kupovine“, pogodiće
# oko 84% sesija, ali neće pronaći nijednog kupca. Zato gledamo koliko kupovina pronalazi i
# koliko često greši kada najavi kupovinu.
# Granica zaključka je važna. Koristimo podatke o celoj sesiji. Za predviđanje u trenutku
# ulaska na sajt još ne znamo trajanje posete. Morali bismo i da proverimo da li je vrednost
# stranica (PageValues) računata samo iz ranijih transakcija.
# Pokretanje iz foldera 02_Kod — python domaci4_sa_komentarima.py
# Skripta upisuje rezultate na ista mesta kao original. Oznake # %% razdvajaju celine koje u
# editoru možeš pokretati redom.
# %% 1. Učitavanje podataka i priprema izlaznih foldera
# Path sastavlja putanje do fajlova. pandas (pd) obrađuje tabele, a pyplot (plt) crta
# grafikone. NumPy (np) je uvezen u originalu, mada ga ovde direktno ne pozivamo.
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
# Iz scikit-learn biblioteke uvozimo alate za podelu podataka, pripremu kolona, obuku SVM
# klasifikatora (SVC) i ocenjivanje. Svaki je objašnjen tamo gde ga koristimo.
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, confusion_matrix, ConfusionMatrixDisplay,
                             RocCurveDisplay, PrecisionRecallDisplay)

# Za .py fajl resolve daje punu putanju, parents[0] je 02_Kod, a parents[1] glavni folder. U
# Jupyter-u obično nema __file__, pa polazimo od trenutnog foldera i po potrebi idemo nivo
# iznad.
root = Path(__file__).resolve().parents[1] if "__file__" in globals() else Path.cwd()
if root.name == "02_Kod":
    root = root.parent
# Operator / nad Path objektima spaja delove putanje. Petlja pravi oba foldera i njihove
# roditelje ako nedostaju. exist_ok dozvoljava ponovno pokretanje.
tables = root / "03_Rezultati/Tabele"
plots = tables.parent / "Grafikoni"
for folder in [tables, plots]:
    folder.mkdir(parents=True, exist_ok=True)

# Funkcija prima tabelu i ime bez nastavka. CSV čuva i indeks redova. Kodiranje utf-8-sig
# pomaže Excelu da prikaže naša slova.
def save_table(frame, name):
    frame.to_csv(tables / (name + ".csv"), encoding="utf-8-sig")

# Redom prilagođavamo razmake, čuvamo PNG, prikazujemo ga i zatvaramo figuru. Pri pokretanju
# iz terminala zatvori prozor grafikona da bi program nastavio.
def save_plot(name):
    plt.tight_layout()
    plt.savefig(plots / (name + ".png"), dpi=155)
    plt.show()
    plt.close()

# read_csv učitava tabelu. shape daje (12330, 18), uključujući ciljnu kolonu. head(3) bira
# prva tri reda, a .T okreće prikaz da bi se atributi lakše čitali.
data = pd.read_csv(root / "01_Podaci/online_shoppers_intention.csv")
print(data.shape)
print(data.head(3).T)

# %% 2. Provera kvaliteta i raspodele klasa
# Za svaku kolonu proveravamo tip, broj praznih polja i broj različitih vrednosti. isna() daje
# True za prazno polje, a sum() broji True vrednosti po koloni.
quality = pd.DataFrame({"tip": data.dtypes, "nedostaje": data.isna().sum(),
                        "različitih": data.nunique()})
print(quality)
save_table(quality, "kvalitet")
# describe daje broj vrednosti, srednju vrednost, standardnu devijaciju, minimum, kvartile i
# maksimum za numeričke kolone.
save_table(data.describe().T, "statistika")
# duplicated označava ponavljanja posle prvog identičnog reda. Dva any poziva svode proveru
# prvo na kolone pa na celu tabelu. Ako postoji prazno polje, assert u običnom pokretanju
# zaustavlja skriptu.
print("Identični redovi posle prvog pojavljivanja:", data.duplicated().sum())
assert not data.isna().any().any()
# Jednake zapise zadržavamo samo jednom da ne završe i u obuci i u testu.
# Uklanjamo 125 ponavljanja pre podele. Moguće je da su neke posete slučajno imale iste
# vrednosti. Bez identifikatora sesije ne možemo dokazati da je svako ponavljanje ista poseta.
df = data.drop_duplicates()
# value_counts broji pojave svake klase. sort_index stavlja False pre True, pa tim redom
# dodeljujemo nazive. Ostaje 10.297 sesija bez kupovine i 1.908 sa kupovinom.
counts = pd.DataFrame({"Original": data.Revenue.value_counts(),
                       "Posle obrade": df.Revenue.value_counts()}).sort_index()
counts.index = ["Bez kupovine", "Kupovina"]
print(counts)
save_table(counts, "klase")
# barh crta horizontalne stubiće. bar_label dodaje broj uz svaki stubić, a xlim ostavlja
# prostor za oznake.
ax = counts["Posle obrade"].plot.barh(color=["#204262", "#008779"], figsize=(7, 2.5))
ax.bar_label(ax.containers[0], padding=4)
ax.set(xlim=(0, 11800), xlabel="Broj sesija", title="Ishod posete nakon obrade")
save_plot("klase")

# %% 3. Stratifikovana podela i transformacije unutar modela
# X sadrži samo ulaze. Ako ostavimo Revenue u X, model bi već video odgovor. y je niz stvarnih
# ishoda. Pretvaranjem u int dobijamo 0 za False i 1 za True.
X = df.drop(columns="Revenue")
y = df.Revenue.astype(int)
# tr znači obuka (9.764 reda), te test (2.441 red). Xtr i ytr idu zajedno, kao i Xte i yte.
# stratify održava približno isti udeo kupovina u oba dela. Broj 42 fiksira slučajnu podelu da
# bismo mogli da ponovimo eksperiment.
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
print(pd.DataFrame({"Obuka": ytr.value_counts(), "Test": yte.value_counts()}))
# Brojevi regiona, pregledača i sistema predstavljaju oznake, bez prirodnog poretka.
cat = ["Month", "OperatingSystems", "Browser", "Region", "TrafficType", "VisitorType"]
# Preostalih deset kolona čine brojevi stranica i trajanja poseta za tri tipa sadržaja, stope
# BounceRates i ExitRates, vrednost stranica i blizina posebnog dana. Weekend izdvajamo jer
# već ima dve logičke vrednosti.
num = X.columns.drop(cat + ["Weekend"])
# ColumnTransformer zadaje za svaku grupu ime, postupak i kolone. StandardScaler oduzima
# prosek i deli standardnom devijacijom. Tako trajanje u sekundama neće dominirati rastojanjem
# samo zato što ima veću skalu od stope izlaska.
# OneHotEncoder za svaku poznatu kategoriju pravi kolonu 0/1. Na primer, za posetu u maju
# kolona Month_May je 1, a ostali meseci su 0. Nepoznata kategorija dobija sve nule za taj
# atribut. sparse_output=False daje običnu gustu matricu. passthrough propušta Weekend bez
# promene.
prep = ColumnTransformer([("brojevi", StandardScaler(), num),
                          ("kategorije", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat),
                          ("vikend", "passthrough", ["Weekend"])])
# SVM traži granicu koja razdvaja klase uz široku marginu i kaznu za kršenja te margine.
# Potporni vektori su primeri koji određuju granicu. RBF jezgro daje veću sličnost bliskim
# primerima i omogućava zakrivljenu granicu u prostoru ulaza. cache_size je prostor za keš
# jezgra u MB.
# Pipeline povezuje pripremu i klasifikator. Pri fit učenju proseci, standardne devijacije i
# kategorije određuju se samo na delu za obuku. Pri predict koristimo te iste naučene
# transformacije. Time sprečavamo da validacioni ili test podaci utiču na pripremu obuke.
model = Pipeline([("priprema", prep), ("svm", SVC(kernel="rbf", cache_size=400))])

# %% 4. Izbor parametara prema F1 meri na obučavajućem skupu
# Hiperparametre biramo pre pojedinačne obuke. Prefiks svm__ upućuje na korak svm u
# Pipeline-u. Dve opcije za svaki od tri parametra daju 2 × 2 × 2 = 8 kombinacija.
# C određuje kaznu za kršenje margine. Veće C jače kažnjava greške u obuci i može povećati
# rizik od preprilagođavanja.
# class_weight=None daje jednake težine. balanced daje veću težinu ređoj klasi, pa propuštena
# kupovina više košta tokom obuke.
# gamma određuje domet uticaja pojedinačnog primera. Veća gamma znači uži uticaj. scale računa
# vrednost iz broja ulaza i varijanse transformisanih podataka, a 0,01 je fiksna vrednost.
params = {"svm__C": [1, 10], "svm__class_weight": [None, "balanced"],
          "svm__gamma": ["scale", 0.01]}
# Delimo samo obučavajući skup na tri dela sa sličnim udelom klasa. Dva dela koristimo za
# obuku, treći za proveru. Svaki deo jednom služi za proveru. shuffle meša primere pre podele.
cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
# GridSearchCV rangira kombinacije po prosečnom F1 za klasu 1. n_jobs=1 obrađuje poslove
# redom, a error_score='raise' prijavljuje grešku ako obuka ne uspe.
search = GridSearchCV(model, params, scoring="f1", cv=cv, n_jobs=1, error_score="raise")
# Ovde se čeka najduže. Ima 8 × 3 = 24 obuke za proveru kombinacija. Zatim se pobednik
# automatski ponovo obučava na svih 9.764 primera obuke.
search.fit(Xtr, ytr)
# Rang 1 je najbolji. Iako u nazivu mean_test_score piše test, ovo je prosek na tri
# validaciona dela obuke. std_test_score pokazuje koliko se ocene razlikuju između delova.
# Završni test tek sledi.
results = pd.DataFrame(search.cv_results_).sort_values("rank_test_score")
save_table(results, "validacija")
print(results[["params", "mean_test_score", "std_test_score"]].to_string(index=False))
print("Izabrani parametri", search.best_params_)

# %% 5. Poređenje na izdvojenom test skupu
# Pretraga je radila sa kopijama modela. Sada obučavamo osnovni SVM sa C=1, gamma='scale' i
# jednakim težinama. best_estimator_ je već obučen sa izabranim parametrima C=10, gamma=0,01 i
# balanced.
model.fit(Xtr, ytr)
models = {"Osnovni SVM": model, "Odabrani SVM": search.best_estimator_}
# Rečnik scores čuva mere po nazivu modela. Tabela pred počinje stvarnim ishodima. Indeks
# povezuje svaku prognozu sa redom originalnog skupa.
scores = {}
pred = pd.DataFrame({"Stvarno": yte})
# Petlja prolazi kroz oba klasifikatora. predict dobija samo Xte i vraća odluke 0 ili 1. yte
# koristimo za ocenjivanje.
for name, clf in models.items():
    p = clf.predict(Xte)
    pred[name] = p
    # Tačnost je udeo svih tačnih odluka. Preciznost pita koliko je najavljenih kupovina stvarno
    # ostvareno. Odziv pita koliko smo stvarnih kupovina prepoznali.
    # F1 je harmonijska sredina preciznosti i odziva, 2PR/(P+R). Nizak rezultat jedne mere spušta
    # F1. Za ROC AUC koristimo decision_function jer nam treba rangiranje sesija. Ovaj skor nije
    # verovatnoća.
    scores[name] = [accuracy_score(yte, p), precision_score(yte, p), recall_score(yte, p),
                    f1_score(yte, p), roc_auc_score(yte, clf.decision_function(Xte))]
# Svaki model čini jedan red, a svaka mera jednu kolonu. round(4) zaokružuje samo ispis. CSV
# sadrži izvorne vrednosti.
metrics = pd.DataFrame.from_dict(scores, orient="index",
                                columns=["Tačnost", "Preciznost", "Odziv", "F1", "ROC AUC"])
print(metrics.round(4))
save_table(metrics, "metrike")
save_table(pred, "predikcije")
# Jedna figura ima dva grafikona. zip uparuje svaki grafikon sa imenom odgovarajućeg modela.
# Redovi matrice su stvarne klase, kolone predviđene. Redosled je 0 pa 1.
# Kako pročitati matricu odabranog modela na odbrani
# Gore levo  (TN)  1.834 ispravno prepoznate posete bez kupovine.
# Gore desno (FP)    225 puta najavljena kupovina koja se nije dogodila.
# Dole levo  (FN)     87 propuštenih kupovina.
# Dole desno (TP)    295 ispravno prepoznatih kupovina.
# Preciznost = 295 / (295 + 225) = 56,73%. Odziv = 295 / (295 + 87) = 77,23%. F1 = 2 × 295 /
# (2 × 295 + 225 + 87) = 0,654.
# Zašto biramo model sa manjom tačnošću? Pronalazi 98 dodatnih kupovina (295 umesto 197), uz
# 155 dodatnih lažnih najava (225 umesto 70). F1 raste sa 0,607 na 0,654. Ako su lažne najave
# posebno skupe, osnovni model može biti bolji izbor.
fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
for ax, name in zip(axes, models):
    cm = confusion_matrix(yte, pred[name])
    print(name, cm)
    ConfusionMatrixDisplay(cm, display_labels=["Bez kupovine", "Kupovina"]).plot(
        ax=ax, cmap="Blues", colorbar=False, values_format="d")
    ax.set(title=name, xlabel="Predviđeni ishod", ylabel="Stvarni ishod")
save_plot("matrice")

# %% 6. Ponašanje modela pri promeni praga odluke
# Ako spustimo prag odluke, više sesija označavamo kao kupovine. Obično pronalazimo više
# kupaca uz više lažnih najava. Krive prikazuju različite pragove, dok matrice iznad prikazuju
# podrazumevanu odluku.
# Levo ROC prikazuje odziv u odnosu na udeo lažnih najava među stvarnim negativnim primerima,
# FP/(FP+TN). AUC od 0,904 znači da model u oko 90,4% slučajno izabranih parova daje viši skor
# kupovini nego poseti bez kupovine, uz pola boda za izjednačenja.
# Desno pratimo preciznost i odziv. Ova kriva je korisna kada je pozitivna klasa retka jer
# direktno pokazuje koliko možemo verovati najavama kupovine pri različitim nivoima odziva.
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for name, clf in models.items():
    RocCurveDisplay.from_estimator(clf, Xte, yte, ax=axes[0], name=name)
    PrecisionRecallDisplay.from_estimator(clf, Xte, yte, ax=axes[1], name=name)
axes[0].set(title="ROC kriva", xlabel="Udeo lažno pozitivnih", ylabel="Odziv")
axes[1].set(title="Preciznost i odziv", xlabel="Odziv", ylabel="Preciznost")
save_plot("krive")

