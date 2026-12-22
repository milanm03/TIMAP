import fitz
from pathlib import Path
navy=(.06,.16,.26)
teal=(.01,.39,.38)
def txt(x,y,w,h,s,size=11,b=False,c=navy):
    r=p.insert_textbox((x,y,x+w,y+h),s,fontname="BoldA" if b else "RegA",fontsize=size,color=c,lineheight=1.32)
    assert r>=0,(s[:25],r)
def page(title):
    global p,y
    p=d.new_page(width=595,height=842)
    for name,file in [('RegA','arial'),('BoldA','arialbd')]:
        p.insert_font(fontname=name,fontfile='C:/Windows/Fonts/'+file+'.ttf')
    txt(40,28,515,20,'TIMAP    /    DOMAĆI  02                                     NBA    •    2022/23',10,True,teal)
    txt(40,60,520,40,title,22,True)
    p.draw_line((40,790),(555,790),color=teal)
    txt(40,802,510,20,label,9,True,teal)
    txt(530,802,40,20,'%02d'%len(d),9,True)
    y=110
def block(title,s):
    global y
    txt(40,y,515,25,title,13,True,teal)
    y+=25
    r=p.insert_textbox((40,y,555,782),s,fontname='RegA',fontsize=11.4,color=navy,lineheight=1.34)
    assert r>=0,(title,r)
    y=782-r+16
def pic(name,h):
    global y
    assert y+h<790,(name,y)
    p.insert_image((40,y,555,y+h),filename='03_Rezultati/Grafikoni/'+name+'.png')
    y+=h+12
def table(rows):
    global y
    for i,row in enumerate(rows):
        p.draw_rect((40,y,555,y+24),fill=navy if not i else (.92,.96,.96) if i%2 else (.97,.98,.99),width=0)
        for x,s in zip([49,174,233,304,386,477],row.split('|')):
            txt(x,y+5,123,19,s,10,not i,(1,1,1) if not i else navy)
        y+=24
    y+=13
def finish(name):
    d.subset_fonts()
    d.save('04_Dokumentacija/'+name+'.pdf',garbage=4,deflate=True)
    d.close()
label='KLASTERIZACIJA NBA IGRAČA    /    IZVEŠTAJ'
d=fitz.open()
page('Statistički profili NBA igrača')
block('Cilj i uzorak','Da li se igrači mogu grupisati prema ulozi u napadu i skoku? Iz skupa NBA Players (Kaggle, Justinas) izdvojena je sezona 2022/23. Od 539 igrača zadržano je 405 sa najmanje 30 nastupa da bi se smanjio uticaj kratkih nastupa tokom sezone. Svaki igrač se javlja jednom. U odabranim atributima nema nedostajućih vrednosti.')
block('Priprema podataka','Korišćeni su poeni, skokovi i asistencije po utakmici, udeo u završavanju napada, efikasnost šuta (TS), udeli u napadačkim i odbrambenim skokovima i procenat asistencija. Svaki atribut je standardizovan zbog različitih skala. Ime i tim služe samo za identifikaciju.')
block('Izbor broja grupa','Za k od 2 do 10 upoređeni su K-Means sa 40 inicijalizacija i aglomerativna metoda Ward. Najveću prosečnu siluetu oba postižu za k = 2 (0,333 i 0,344). To je osnovna podela. Vrednosti ukazuju na preklapanje profila.')
pic('izbor_k',165)
block('Šta se menja dodavanjem treće grupe?','Inercija K-Means opada sa 2.304 na 1.652 pri prelasku sa dve na tri grupe, a zatim na 1.474 za četiri. Zbog ovog usporavanja dodatno je analizirano k = 3. Silueta tada iznosi 0,324 za K-Means i 0,290 za Ward. Treća grupa olakšava tumačenje skakačkog profila uz slabiju razdvojenost.')
block('Izvor podataka','https://www.kaggle.com/datasets/justinas/nba-players-data')
page('Rezultati i poređenje metoda')
table(['Metoda i grupa|Igrača|Poeni|Skokovi|Asistencije|USG','K-Means  G1|309|7,91|3,67|1,51|16,1%','K-Means  G2|96|19,77|5,34|5,15|25,2%','Ward  G1|332|8,26|3,55|1,78|16,5%','Ward  G2|73|21,93|6,41|5,10|26,6%'])
block('Dve grupe prema napadačkoj ulozi','Tabela prikazuje proseke u izvornim jedinicama. Obe metode izdvajaju igrače sa više poena i asistencija. Ward u tu grupu svrstava 73 igrača, od kojih 65 i K-Means svrstava u G2. Korigovani Randov indeks (ARI) iznosi 0,607. Udeo u napadu i poeni su snažno povezani (r = 0,85), dok je prosečni TS kod obe K-Means grupe približno 58%.')
pic('napad2',182)
block('Tri grupe otkrivaju razliku u skoku','Broj skokova i udeo u odbrambenim skokovima pozitivno su povezani (r = 0,75). K-Means izdvaja 93 igrača sa prosečno 6,29 skokova i 1,38 asistencija. Ward izdvaja sličan profil od 77 igrača sa 5,51 skokom i 1,09 asistencija. Zajedničko im je 70 igrača. ARI za tri grupe iznosi 0,650.')
block('Zaključak i ograničenja','Najjasnija razlika je obim napadačke uloge. Dodatna podela pomaže da se uoče skakači. Statistike po utakmici zavise i od minutaže, a povezani atributi mogu pojačati težinu iste veštine. Grupe opisuju učinak u jednoj sezoni i ne predstavljaju rang kvaliteta.')
finish('Izvestaj_za_predaju')
label='PRIPREMA ZA ODBRANU    /    VODIČ KROZ KOD'
d=fitz.open()
page('01   Od CSV fajla do matrice X')
block('Kako da započneš odbranu','„Istraživao sam koje statističke profile igrača možemo prepoznati bez unapred zadatih pozicija. Jedan red predstavlja jednog igrača u sezoni 2022/23. Algoritmi dobijaju osam brojeva po igraču. Imena koristim tek za tumačenje grupa.“')
block('Prva ćelija • izbor uzorka','read_csv učitava 12.844 zapisa. Filter season bira jednu sezonu kako se isti igrač ne bi pojavio u više godina. Uslov gp >= 30 uklanja 134 igrača. Prag je praktičan izbor za stabilnije proseke. Može isključiti povređene igrače i ne garantuje jednaku minutažu.')
block('Kako čitati kolone','pts, reb i ast su proseci po utakmici. usg_pct procenjuje udeo timskih napada koje igrač završava dok je na terenu. ts_pct meri efikasnost poentiranja uz dvojke, trojke i slobodna bacanja. oreb_pct i dreb_pct opisuju udeo osvojenih dostupnih skokova u napadu i odbrani. ast_pct procenjuje udeo pogodaka saigrača kojima je igrač asistirao dok je bio na terenu. Vrednost 0,263 čitaj kao 26,3%.')
block('Kontrola kvaliteta','is_unique proverava ponavljanje imena u izabranoj sezoni. isfinite proverava da li su sve vrednosti konačni brojevi. describe prikazuje prosek, rasipanje i kvartile. Maksimum od 33,1 poena je moguć učinak i zato je zadržan.')
block('Zašto StandardScaler?','Računamo z = (x − prosek) / standardna devijacija. Jokićevih 24,5 poena je oko 2,03 standardne devijacije iznad proseka od 10,73. Bez skaliranja razlika od 10 poena dominirala bi razlikom od 0,10 u TS. Rezultat je matrica X sa 405 redova i 8 kolona.')
page('02   Kako čitati korelacije')
pic('korelacije',343)
block('Druga ćelija • values.corr()','Pirsonov koeficijent meri linearnu povezanost od −1 do 1. Svaka ćelija poredi dve kolone za svih 405 igrača. Dijagonala je 1 jer je svaka promenljiva savršeno povezana sa sobom. Nula ne isključuje nelinearnu vezu.')
block('Tri primera koja vredi zapamtiti','ast i ast_pct imaju r = 0,90. Obe mere opisuju kreaciju igre. pts i usg_pct imaju r = 0,85, pa igrači koji češće završavaju napade obično daju više poena. usg_pct i ts_pct imaju r oko −0,02. Veća uloga sama po sebi malo govori o efikasnosti.')
block('Da li je ovo problem?','Standardizacija ne uklanja korelaciju. Dve bliske mere asistiranja mogu pojačati uticaj kreacije igre na rastojanje. Za proveru osetljivosti mogla bi se ponoviti analiza bez ast_pct i uporediti članstva.')
page('03   Kako smo izabrali k')
block('K-Means korak po korak','Za izabrano k algoritam postavi početne centre, dodeli svakog igrača najbližem centru i ponovo izračuna centre kao proseke članova grupa. Ponavlja postupak do konvergencije. Centroid je zamišljeni prosečni profil i ne mora odgovarati stvarnom igraču.')
block('Rastojanje i inercija','Euklidsko rastojanje je koren zbira kvadrata razlika po kolonama. Ako su razlike 3 i 4, rastojanje je 5. Inercija sabira kvadrate rastojanja igrača do njihovih centara. n_init=40 bira najbolje od 40 pokretanja po inerciji. random_state=42 omogućava ponavljanje.')
pic('izbor_k',173)
block('Zašto ne biramo najmanju inerciju?','Sa više centara inercija uglavnom opada. Tražimo mesto gde se pad usporava. Ovde je smanjenje približno 652, pa 178. Zato je k = 3 zanimljivo za detaljniju analizu.')
block('Kako radi silueta?','Za igrača je a prosečno rastojanje do ostalih u istoj grupi, a b najmanje prosečno rastojanje do članova neke druge grupe. Silueta je (b − a) / max(a, b). Ako je a = 2 i b = 3, rezultat je 0,33. Blizu 1 znači dobro odvajanje, oko 0 graničan slučaj, a ispod 0 moguću lošu dodelu. Prosek je najveći za dve grupe kod obe metode.')
page('04   Ward i dendrogram')
block('Kako nastaje hijerarhija?','Svaki igrač počinje kao zaseban klaster. Ward u svakom koraku spaja dve grupe čijim se spajanjem najmanje povećava zbir kvadrata odstupanja unutar grupa. Jednom spojene grupe ostaju zajedno. K-Means, nasuprot tome, može premestiti igrača tokom iteracija.')
pic('dendrogram',190)
block('Šta da pokažeš na slici','Čitaj odozdo nagore. Visina horizontalne veze zavisi od porasta unutrašnje varijabilnosti pri spajanju. Povuci zamišljenu horizontalnu liniju odmah ispod najvišeg spoja. Preseca dve grane, što daje dve grupe. Spusti je ispod drugog najvišeg spoja, a iznad trećeg, i dobićeš tri.')
block('Da li je prikazano samo 20 igrača?','U stablu je svih 405 igrača. Parametar p=20 sa lastp sažima donje grane radi čitljivosti. Brojevi u zagradama označavaju koliko igrača obuhvata podstablo. SciPy crta stablo, dok AgglomerativeClustering iz scikit-learn daje oznake grupa.')
block('Pitanje profesora • zašto Ward?','Radimo sa standardizovanim numeričkim atributima i želimo kompaktne grupe. Ward i K-Means prate rasipanje unutar grupa, ali Ward bira sledeće spajanje lokalno. To objašnjava zašto se podele mogu razlikovati.')
page('05   Igrači iza proseka')
pic('skok3',185)
block('Četvrta ćelija • kako imenovati grupe','groupby računa proseke u izvornim jedinicama. Grupe su unutar svake metode poređane po poenima. Kod K-Means G1 ima 227 igrača sa manjim prosečnim učinkom, G2 ima 93 skakača, a G3 ima 85 nosilaca napada. Kod Warda skakači su G1, pa iste boje na grafikonima ne moraju označavati isti profil.')
table(['Igrač|Poeni|Skokovi|Asist.|K-Means|Ward','Jokić|24,5|11,8|9,8|G3|G3','Dončić|32,4|8,6|8,0|G3|G3','Vučević|17,6|11,0|3,2|G2|G3'])
block('Kako objasniti Vučevića?','Ima 11 skokova i 17,6 poena. Po skoku se ističe, a po poenima je bliži nosiocima napada. K-Means ga svrstava među skakače, Ward među nosioce napada. Ovo je tumačenje profila. Odluka uključuje svih osam atributa.')
block('Kako proveriti slaganje?','U presek3.csv redovi su K-Means, kolone Ward. Od 93 igrača iz K-Means G2, Ward stavlja 70 u G1, osam u G2 i 15 u G3. ARI poredi parove igrača uz korekciju za slučajnost. Vrednost 1 znači iste podele do preimenovanja, a oko 0 slaganje na nivou slučajnosti. ARI od 0,650 ne znači 65% tačnosti.')
page('06   Pitanja i kratko izlaganje')
pic('PCA2',172)
block('Zašto se tačke preklapaju?','PCA kombinuje osam atributa u dve ose koje čuvaju oko 41,0% i 34,0% varijanse. Prikaz gubi oko četvrtine varijanse. Klasterizacija je rađena u svih osam dimenzija. Svaka tačka predstavlja igrača, a boja njegovu grupu.')
block('Zašto nema trening i test skupa?','Cilj je opisati strukturu ove sezone. Nema ciljne kolone ni poznatih tačnih oznaka. Zato koristimo siluetu za razdvojenost grupa i ARI za poređenje dve podele. Za primenu na naredne sezone trebalo bi proveriti stabilnost rezultata.')
block('Koji algoritam je bolji?','Za dve grupe Ward ima nešto višu siluetu (0,344 prema 0,333). Za tri grupe K-Means ima višu (0,324 prema 0,290). Veći ARI za tri grupe znači da se metode više slažu, iako su grupe prema silueti slabije odvojene.')
block('Predlog izlaganja za kraj odbrane','„Na 405 igrača primenio sam dve metode i uporedio od dve do deset grupa. Obe metode najbolje razdvajaju dve grupe po silueti. Najviše se razlikuju u poenima i asistencijama. Kod K-Means efikasnost šuta je skoro ista u obe grupe. Kada uvedem treću grupu, mogu posebno da opišem skakače. Vučević je dobar primer igrača koji ima osobine dva profila. Rezultate bih zato koristio za opis uloga, uz ograničenje da statistika zavisi i od minutaže.“')
finish('Priprema_za_odbranu')
