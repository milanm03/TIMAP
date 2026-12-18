"""Pravi zaseban PDF sa govorom i odgovorima za odbranu domaćeg."""
from pathlib import Path
import fitz
from matplotlib import font_manager

BASE = Path(__file__).resolve().parent
PAGES = [
('1. Govor: tema i podaci', '''Ovo je tekst koji možeš doslovno da izgovoriš. Strane 1–3 čine povezani govor od približno 7–9 minuta. Ostale strane su odgovori koje koristiš ako profesor postavi pitanje. Brojke su iz našeg izvršenog domaćeg.

„Za prvi domaći izabrao sam procenu prosečnog broja skokova NBA igrača pomoću linearne regresije. Košarku sam izabrao zato što su mi podaci zanimljivi, a prosečan broj skokova je numerička promenljiva koja odgovara regresionom zadatku.

Koristio sam skup NBA Players autora Justinas sa Kaggle-a. Kaggle je jedan od izvora dozvoljenih u zadatku, a ovaj skup nije korišćen u dostavljenim vežbama. Originalna tabela ima 12.844 zapisa iz više sezona. Za svoj rad izabrao sam sezonu 2022/23, koja je poslednja dostupna u preuzetoj verziji, i dobio 539 igrača.

Jedan red u mojoj analizi predstavlja jednog igrača u toj sezoni. Ciljna promenljiva je reb, odnosno prosečan broj skokova po utakmici. Pet ulaznih promenljivih su visina u centimetrima, težina u kilogramima, godine igrača, prosečan broj poena i prosečan broj asistencija po utakmici. Poeni, asistencije i skokovi su proseci, a ne sezonski zbirovi.

Važno je da ovo nije prognoza sledeće utakmice ili buduće sezone. Procenjujem sezonski prosek skokova za izdvojene igrače iz drugih poznatih karakteristika iste sezone. Poene i asistencije te sezone ne bih mogao da koristim za prognozu pre njenog početka.

Prvo sam proverio strukturu tabele, tipove podataka, nedostajuće i neispravne vrednosti i ponovljene igrače. U kolonama koje koristim nema praznih, nenumeričkih ili beskonačnih vrednosti i u izabranoj sezoni nema ponovljenih imena. Zato nije bila potrebna imputacija.

Zadržao sam svih 539 igrača. Među njima su 103 igrača sa manje od 20 nastupa. Njihovi proseci su manje stabilni i to sam naveo kao ograničenje. Nisam uklanjao igrače samo zato što su veoma visoki ili imaju ekstreman učinak. Ime, tim i izvorni CSV indeks nisu ulazi modela.“'''),
('2. Govor: postupak i modeli', '''„Podatke sam podelio u odnosu 80 prema 20. Trening skup ima 431 igrača, a test skup 108 igrača. Koristio sam random_state jednako 42 da bi podela bila ponovljiva. Nijedan igrač se ne pojavljuje u oba skupa.

Korelacije i grafikone raspodela računao sam na trening skupu. Test nisam koristio za izbor ulaza ili podešavanje modela. Pet ulaza bilo je unapred zadato.

Na treningu je korelacija poena sa skokovima približno 0,627, visine sa skokovima 0,484, a težine sa skokovima 0,473. Godine imaju slabu linearnu povezanost, oko 0,086. To su povezanosti u ovom uzorku i ne predstavljaju dokaz uzročnosti.

Osnovni model je višestruka linearna regresija, odnosno LinearRegression iz scikit-learn biblioteke. Višestruka znači da koristim više ulaznih promenljivih. Model procenjuje skokove kao slobodan član plus zbir proizvoda svakog ulaza i njegovog koeficijenta. Koeficijenti se određuju minimizovanjem zbira kvadrata grešaka na trening skupu.

Dodao sam i vrlo jednostavan osnovni model, DummyRegressor, koji za svakog igrača predviđa prosečan broj skokova iz trening skupa. Tako proveravam da li regresija pruža korist u odnosu na stalno predviđanje istog broja.

Za poređenje sam koristio Ridge regresiju. Ona i dalje daje linearnu jednačinu, ali pri učenju kažnjava velike koeficijente. To može pomoći kada su ulazne promenljive povezane. Kod mene su, na primer, visina i težina povezane, ali to samo po sebi ne garantuje da će Ridge biti bolji.

Za Ridge koristim Pipeline sa StandardScaler-om. Standardizacija oduzima trening sredinu i deli trening standardnom devijacijom. Time ulazi dobijaju uporedivu skalu, što je važno zbog kazne nad koeficijentima. Standardizacija se uči unutar svakog trening dela validacije, a ne na celom skupu.

Koristio sam petostruku unakrsnu validaciju samo na trening skupu. Trening se deli na pet delova: četiri služe za obuku, jedan za validaciju, pa se postupak ponovi pet puta. Za Ridge sam pretražio 33 vrednosti parametra alpha od 0,0001 do 10.000. Izabrana vrednost je 10. Model sam izabrao prema prosečnom validacionom RMSE, pre gledanja konačnog testa.“'''),
('3. Govor: rezultati i zaključak', '''„Na konačnom test skupu osnovna linearna regresija ima MAE približno 1,115 skokova po utakmici, RMSE približno 1,440 i R kvadrat približno 0,565.

MAE je prosečna apsolutna razlika između stvarnog i procenjenog proseka. Ovde to znači da model u proseku odstupa oko 1,12 skokova po utakmici. Ne znači da je greška svakog igrača manja od 1,12.

RMSE je koren proseka kvadriranih grešaka. Izražen je u istoj jedinici kao cilj, ali više naglašava velike greške. MSE osnovne regresije je približno 2,074 i izražen je u kvadratu jedinice cilja.

R kvadrat od približno 0,565 znači da je zbir kvadrata grešaka oko 56,5 procenata manji nego kada bismo svuda predviđali prosek stvarnih test vrednosti. To nije procenat tačno pogođenih igrača i nije klasifikaciona tačnost.

Jednostavan model trening proseka ima test RMSE oko 2,183, pa linearna regresija smanjuje RMSE za oko 34 procenta. Dakle, ovih pet ulaza pomaže više nego predviđanje istog proseka za sve igrače.

Ridge ima MAE oko 1,108, RMSE oko 1,432 i R kvadrat oko 0,569. Izabran je jer mu je prosečan trening validacioni RMSE oko 1,3948, dok je za običnu regresiju oko 1,3953. Razlika je veoma mala; ne tvrdim da Ridge ima veliku ili dokazano statistički značajnu prednost. Osnovni rezultat domaćeg ostaje linearna regresija.

Prikazao sam stvarne i procenjene vrednosti, histogram reziduala i reziduale prema proceni. Rezidual definišem kao stvarno minus procenjeno: pozitivan znači da je model potcenio skokove. Na testu postoje i dve negativne procene, što pokazuje ograničenje običnog linearnog modela. Nisam ih prepravljao na nulu pre računanja metrika.

Zaključujem da linearna regresija daje korisnu osnovnu procenu, ali ne opisuje sve razlike među igračima. Nedostaju minutaža, pozicija i timska taktika. Rezultat se odnosi na izdvojene igrače unutar jedne sezone. Za predviđanje buduće sezone koristio bih ranije podatke i vremensku podelu.

U predaji su originalni podaci, tačan podskup koji sam koristio, Python kod, izvršen notebook, grafikoni, metrike i izveštaj od dve strane. Kod ima samoproveru razdvojenosti igrača i prijavljenih metrika.“'''),
('4. Ako profesor pita: jednačina i pojmovi', '''PITANJE: Kako glasi tvoja regresiona jednačina?
„Približno: skokovi = −25,7522 + 0,1160 puta visina + 0,04686 puta težina − 0,01640 puta godine + 0,16786 puta poeni + 0,24024 puta asistencije. Visina je u centimetrima, težina u kilogramima, a poeni i asistencije su proseci po utakmici. U fajlu sa koeficijentima nalaze se precizne vrednosti.“

PITANJE: Kako tumačiš koeficijent visine?
„Uz ostale ulaze nepromenjene, jedan centimetar veće visine povezan je sa oko 0,116 više procenjenih skokova po utakmici. To je uslovna procena modela, a ne tvrdnja da rast od jednog centimetra uzrokuje takvu promenu.“

PITANJE: Zašto je slobodan član negativan?
„To je konstanta koja prilagođava regresionu ravan podacima. Predstavlja vrednost kada su svi ulazi nula, ali igrač visine i težine nula nije realan slučaj. Zato slobodan član ovde nema praktično samostalno značenje.“

PITANJE: Da li najveći koeficijent znači najvažniji ulaz?
„Ne nužno. Ulazi imaju različite jedinice i skale, a povezani prediktori utiču na koeficijente. Ne mogu direktno porediti koeficijent po centimetru i koeficijent po asistenciji kao mere važnosti.“

PITANJE: Šta je Pearson korelacija?
„Mera smera i jačine linearne povezanosti dve promenljive, od minus jedan do jedan. Nula znači odsustvo linearne povezanosti, ali ne isključuje nelinearnu vezu. Korelacija nije uzročnost.“

PITANJE: Zašto je korelacija godina pozitivna, a koeficijent godina negativan?
„Korelacija posmatra samo godine i skokove. Koeficijent u višestrukoj regresiji posmatra godine uz ostale ulaze nepromenjene. Zbog povezanosti među ulazima smerovi ne moraju biti isti.“

PITANJE: Zašto ne predviđaš pobednika?
„Pobednik je kategorija i to je klasifikacioni problem. Zadatak traži linearnu regresiju, pa sam izabrao numerički cilj. Logistička regresija, uprkos imenu, nije isto što i tražena linearna regresija.“'''),
('5. Ako profesor pita: provera i ograničenja', '''PITANJE: Zašto nisi standardizovao običnu regresiju?
„Standardizacija nije neophodna za ovu običnu regresiju. Koeficijenti u originalnim jedinicama lakše se tumače. Kod Ridge-a je važna zato što kazna zavisi od veličine koeficijenata, pa bez standardizacije skale ulaza utiču na kaznu.“

PITANJE: Šta znače alpha i Pipeline?
„Alpha određuje jačinu Ridge kazne: veća vrednost jače ograničava koeficijente. Pipeline povezuje standardizaciju i model i obezbeđuje da se standardizacija tokom validacije uči samo na odgovarajućem trening delu.“

PITANJE: Šta je curenje podataka?
„To je korišćenje informacija koje ne bi bile dostupne u stvarnoj primeni ili iz testa tokom obuke i podešavanja. Zato nisam standardizovao pre podele, birao parametre na testu ili koristio reb kao ulaz. Poeni iste sezone jesu dozvoljeni za ovde definisanu procenu, ali ne bi bili dozvoljeni za prognozu pre početka sezone.“

PITANJE: Da li je model preprilagođen?
„Trening R kvadrat za običnu regresiju je oko 0,667, a test oko 0,565; trening RMSE je oko 1,376, a test oko 1,440. Na testu je rezultat slabiji, ali samo iz jedne podele ne mogu tvrditi da postoji ozbiljno preprilagođavanje. Unakrsna validacija dopunjuje tu procenu.“

PITANJE: Zašto osnovni model ima malo negativan test R kvadrat?
„On predviđa trening prosek, a R kvadrat za test poredi greške sa test prosekom. Ti proseci nisu potpuno isti. Zato je njegov test R kvadrat neznatno negativan, praktično nula.“

PITANJE: Da li su pretpostavke linearne regresije dokazane?
„Ne. Pregledao sam reziduale radi mogućih obrazaca, ali grafikon nije formalni dokaz linearnosti, nezavisnosti ili jednake varijanse. Nisam radio formalne testove ni intervale poverenja. Normalnost reziduala nije neophodna da model napravi predikciju, ali je važna za određene klasične statističke zaključke.“

PITANJE: Kako bi poboljšao rad?
„Dodao bih minutažu i poziciju iz dokumentovanog izvora, pa proverio korist na validaciji. Za buduću sezonu povezao bih uzastopne sezone i koristio vremensku validaciju. Eventualni prag broja nastupa odredio bih unapred, bez biranja prema test rezultatu.“'''),
('6. Šta kažeš dok pokazuješ kod', '''OTVORI kosarka_domaci1.ipynb ILI kosarka_domaci1.py.
„Ovde su FEATURES, pet ulaznih kolona, i TARGET, cilj reb. Putanja se računa iz lokacije skripte, tako da pokretanje ne zavisi od radnog foldera.“

POKAŽI load_data.
„Ova funkcija učitava originalni CSV, bira poslednju sezonu u podacima, proverava tipove, nedostajuće i nemoguće vrednosti i duplikate igrača. Zatim čuva podskup koji sam stvarno koristio. Nema nasumičnog izmišljanja ili ručnog menjanja podataka.“

POKAŽI train_models I explore.
„Ovde najpre odvajam trening i test. Funkciji za korelacije i raspodele prosleđujem samo trening. Zatim učim običnu regresiju i model proseka. GridSearchCV traži Ridge alpha preko pet trening foldova. Promenljiva best dobija se pre računanja test metrika.“

POKAŽI outputs/metrike.csv I test_predikcije.csv.
„Ovo su odvojene trening i test metrike. U drugom fajlu za svakog test igrača čuvam stvarni prosek i procene modela. Metrike nisu ručno upisane: računaju se iz tih predikcija.“

POKAŽI dijagnostika_LinearRegression.png.
„Na prvom grafiku idealne procene bile bi na dijagonali. Što je tačka dalje od nje, greška je veća. Drugi grafikon prikazuje raspodelu grešaka. Treći proverava da li greške imaju obrazac prema proceni; vodoravna linija označava nulu. Pri donjoj granici postoje i negativne procene, pa model nije savršen.“

POKAŽI SAMOPROVERU PRI KRAJU train_models.
„Proveravam da su igrači razdvojeni, da cilj nije ulaz, da su sve predikcije konačne i da se metrike dobijene ponovnim računanjem slažu. Samoprovera proverava ove tehničke uslove, ali nije dokaz da je model statistički idealan.“

AKO NE ZNAŠ ODGOVOR NA DODATNO PITANJE:
„To nisam proveravao u ovom domaćem i ne bih tvrdio bez dodatne analize. Mogu da pokažem šta je u kodu urađeno i koja su ograničenja dobijenog rezultata.“

AKO PROFESOR TRAŽI NAJKRAĆI ZAKLJUČAK:
„Na 539 NBA igrača iz sezone 2022/23 procenio sam prosek skokova iz pet numeričkih ulaza. Test ima 108 igrača. Obična regresija ima MAE oko 1,12 i R kvadrat oko 0,565 i bolja je od stalnog proseka. Ridge daje neznatno bolji rezultat. Ovo je procena iste sezone, uz ograničenja zbog nedostajuće minutaže i pozicije.“

Pre odbrane prođi govor uz otvoren notebook i pronađi svaki pomenuti korak. Ako te profesor pita kako je rad nastao, tačno opiši korišćenu pomoć i svoj doprinos.''')
]


def main():
    font = font_manager.findfont('DejaVu Sans')
    bold = font_manager.findfont(font_manager.FontProperties(family='DejaVu Sans', weight='bold'))
    doc = fitz.open()
    for i, (title, body) in enumerate(PAGES, 1):
        page = doc.new_page(width=595, height=842)
        page.insert_font(fontname='Body', fontfile=font)
        page.insert_font(fontname='Title', fontfile=bold)
        page.insert_text((44, 36), 'DOMAĆI 1  /  PRIPREMA ZA ODBRANU', fontname='Body', fontsize=8, color=(.3,.4,.45))
        page.insert_textbox(fitz.Rect(44, 52, 551, 104), title, fontname='Title', fontsize=15, color=(.07,.29,.39))
        size = 10.5
        while True:
            shape = page.new_shape()
            remaining = shape.insert_textbox(fitz.Rect(44, 108, 551, 790), body, fontname='Body', fontsize=size, lineheight=1.32)
            if remaining >= 0:
                shape.commit()
                break
            size -= .25
            if size < 9:
                raise ValueError(f'Previše teksta na strani {i}')
        page.draw_line((44,805),(551,805),color=(.7,.8,.83),width=.5)
        page.insert_text((44,820), 'Košarka / NBA • Rezultati provereni prema domaćem', fontname='Body', fontsize=8)
        page.insert_text((524,820), f'{i} / {len(PAGES)}', fontname='Body', fontsize=8)
    dest = BASE / 'Odbrana_domaceg_tekst_za_profesora.pdf'
    doc.save(dest, deflate=True)
    doc.close()
    (BASE/'Odbrana_domaceg_tekst_za_profesora.txt').write_text('\n\n'.join(t+'\n\n'+b for t,b in PAGES),encoding='utf-8-sig')
    check = fitz.open(dest)
    assert len(check) == len(PAGES)
    for page, (_, body) in zip(check,PAGES):
        text=page.get_text()
        assert body.splitlines()[-1][-45:] in text.replace('\n',' ') or body.splitlines()[-1][-45:].replace('\n',' ') in text.replace('\n',' ')
    check[0].get_pixmap().save(str(BASE/'outputs/pregled_odbrane.png'))
    print(f'PDF napravljen i proveren: {dest}; {len(check)} strana.')


if __name__ == '__main__':
    main()
