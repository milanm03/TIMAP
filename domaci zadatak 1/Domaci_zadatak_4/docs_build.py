from pathlib import Path
import fitz
import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT = ROOT / '04_Dokumentacija'
metrics = pd.read_csv(ROOT / '03_Rezultati/Tabele/metrike.csv', index_col=0)
selection = pd.read_csv(ROOT / '03_Rezultati/Tabele/izbor_modela.csv', index_col=0)
pred = pd.read_csv(ROOT / '03_Rezultati/Tabele/predikcije.csv', index_col=0)
navy = (.06, .16, .26)

def page(doc, title, paragraphs):
    p = doc.new_page(width=595, height=842)
    for name, file in [('Regular', 'arial'), ('Bold', 'arialbd')]:
        p.insert_font(fontname=name, fontfile='C:/Windows/Fonts/'+file+'.ttf')
    p.insert_text((40, 45), title, fontname='Bold', fontsize=19, color=navy)
    y = 75
    for heading, body in paragraphs:
        p.insert_text((40, y), heading, fontname='Bold', fontsize=12, color=navy)
        y += 12
        available = p.insert_textbox((40, y, 555, 790), body, fontname='Regular', fontsize=11, lineheight=1.25)
        assert available >= 0, heading
        y = 790 - available + 23
    return p

def save(doc, name):
    doc.subset_fonts()
    doc.save(OUT / (name+'.pdf'), garbage=4, deflate=True)
    doc.close()

lines=[]
for name, row in metrics.iterrows():
    lines.append(f'{name}: tačnost {row.iloc[0]:.4f}; preciznost {row.iloc[1]:.4f}; odziv {row.iloc[2]:.4f}; F1 {row.iloc[3]:.4f}; ROC AUC {row.iloc[4]:.4f}.')
cv_winner = selection['CV F1'].idxmax()
test_winner = metrics['F1'].idxmax()
params='\n'.join(f'{name}: CV F1 = {row["CV F1"]:.4f}; {row["Parametri"].replace("model__", "")}' for name,row in selection.iterrows())
intro=[
('Zadatak i podaci', 'Porede se SVM, Naivni Bajes i logistička regresija za prepoznavanje kupovine tokom posete internet prodavnici. Online Shoppers Purchasing Intention (UCI, 2018) ima 12.330 sesija, 17 ulaznih atributa i cilj Revenue: 1 označava kupovinu. CSV i izvorni link priloženi su u 01_Podaci. Izvor: https://doi.org/10.24432/C5F88Q.'),
('Priprema i nezavisan test', 'Nema nedostajućih vrednosti. Uklonjeno je 125 identičnih ponavljanja, pa ostaje 12.205 sesija. Stratifikovana podela sa random_state=42 daje 9.764 primera za obuku i 2.441 za test. Kupovine čine oko 15,6% podataka. Deset numeričkih atributa je standardizovano, šest kategorijskih one-hot kodirano, a Weekend ostaje binaran. Pipeline uči transformacije samo iz trening dela svakog preklopa.'),
('Modeli i izbor parametara', 'SVM koristi RBF jezgro. GaussianNB predstavlja Naivni Bajes: pretpostavlja uslovnu nezavisnost atributa i normalnu raspodelu po atributu unutar klase. Za binarne one-hot kolone normalnost je aproksimacija. Logistička regresija modeluje verovatnoću kupovine preko linearne funkcije atributa i logističke funkcije. Sva tri modela koriste istu trostruku stratifikovanu validaciju i F1 pozitivne klase. Test se ne koristi za izbor parametara.'),
('Izabrani parametri i validacija', params)]
results=[('Mere na istom test skupu', '\n\n'.join(lines)),
('Tumačenje poređenja', f'Najveći prosečan F1 u validaciji ima {cv_winner}; to je izbor pre uvida u test. Najveći F1 na izdvojenom testu ima {test_winner}. F1 povezuje preciznost (udeo stvarnih kupovina među najavljenim) i odziv (udeo pronađenih kupovina). Viša tačnost sama po sebi nije dovoljna: stalno predviđanje klase 0 daje oko 84,35% tačnosti, uz F1 = 0. Krive i matrice za sva tri modela priložene su u 03_Rezultati/Grafikoni.'),
('Ograničenja i zaključak', 'Poređenje važi za ovu podelu i ispitane parametre; nije dokaz opšte nadmoći jednog algoritma. Različite porodice imaju različite pretpostavke i broj kombinacija. Povezani atributi mogu otežati rad Naivnog Bajesa. F1 je izabran zbog manjinske klase kupovina. Konačan izbor u primeni zavisi i od cene propuštenih kupovina i lažnih najava. Koriste se podaci o celoj sesiji, uključujući PageValues: za prognozu tokom posete potrebno je ograničiti ulaze na tada dostupne podatke i proveriti poreklo PageValues.')]
d=fitz.open(); page(d,'Klasifikacija poseta internet prodavnici',intro); page(d,'Poređenje rezultata i zaključak',results); save(d,'Izvestaj_za_predaju')
d=fitz.open(); page(d,'Priprema za odbranu',[
('Šta je predmet zadatka?', 'Nadgledana binarna klasifikacija: iz opisa sesije predviđamo Revenue. Obavezno objasniti sva tri klasifikatora i poređenje na istom testu.'),
('Kako rade tri algoritma?', 'SVM traži granicu sa širokom marginom; RBF omogućava nelinearnost. C reguliše kaznu za greške, gamma domet uticaja primera. Naivni Bajes primenjuje Bajesovu formulu uz pretpostavku uslovne nezavisnosti; GaussianNB procenjuje srednje vrednosti i varijanse. var_smoothing stabilizuje račun. Logistička regresija koristi sigmoid linearne kombinacije ulaza; C upravlja regularizacijom, a class_weight težinama klasa.'),
('Kako sprečavamo curenje podataka?', 'Test je izdvojen pre podešavanja. GridSearchCV u svakom od tri preklopa ponovo obučava i pripremu i model. Konačan model se ponovo obučava na celom trening skupu. Svi modeli dobijaju iste trening i test primere.'),
('Kako čitamo mere i matrice?', 'Redovi matrice su stvarne klase, kolone predviđene; redosled je bez kupovine pa kupovina. Preciznost = TP/(TP+FP), odziv = TP/(TP+FN), F1 = 2TP/(2TP+FP+FN). ROC AUC koristi decision_function za SVM i logističku regresiju, a verovatnoću klase 1 za Naivni Bajes.'),
('Šta su rezultati?', '\n'.join(lines))]); save(d,'Priprema_za_odbranu')
d=fitz.open(); page(d,'Govor za odbranu',[
('Cilj i priprema', 'Analizirao sam da li se poseta internet prodavnici završava kupovinom. Uzeo sam javno dostupan UCI skup sa 12.330 sesija. Uklonio sam 125 duplikata i izdvojio 20% podataka za nezavisan test. Numeričke atribute sam standardizovao, a kategorijske kodirao binarnim kolonama.'),
('Postupak', 'Uporedio sam tri obavezna algoritma: SVM sa RBF jezgrom, Gaussov Naivni Bajes i logističku regresiju. Parametre sam birao samo na trening podacima, trostrukom stratifikovanom validacijom. Koristio sam F1 jer su kupovine ređe i sama tačnost može zavarati. Sve transformacije su unutar Pipeline postupka.'),
('Rezultati', '\n'.join(lines)),
('Zaključak', f'Prema validacionoj F1 meri izabrao bih model {cv_winner}. Na testu najveći F1 ima {test_winner}. Preciznost pokazuje pouzdanost najava, a odziv koliko kupovina pronalazimo. Rezultati su vezani za ovaj skup i podelu. Za predviđanje tokom posete potrebno je koristiti samo tada poznate informacije i proveriti PageValues.')]); save(d,'Govor_za_odbranu')
print('Obnovljena sva tri PDF dokumenta; izveštaj ima dve strane.')
