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
    txt(40,28,515,20,'TIMAP    /    DOMAĆI  04                                SVM    •    INTERNET PRODAVNICA',10,True,teal)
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
label='KLASIFIKACIJA POSETA    /    IZVEŠTAJ'
d=fitz.open()
page('Kupovina u internet prodavnici')
block('Cilj analize','Može li se na osnovu ponašanja posetioca prepoznati sesija koja se završila kupovinom? Ciljna promenljiva Revenue ima dve vrednosti. Klasa 1 označava kupovinu, a klasa 0 posetu bez kupovine.')
block('Podaci i priprema','Skup Online Shoppers Purchasing Intention (UCI, 2018) sadrži 12.330 sesija i 17 ulaznih atributa. Nema nedostajućih vrednosti. Uklonjeno je 125 identičnih ponavljanja da se isti zapisi ne bi pojavili u oba dela skupa. Time su možda izostavljene i različite posete istog ponašanja.')
pic('klase',144)
block('Podela i transformacije','Od 12.205 sesija, 9.764 su korišćene za obuku, a 2.441 za test. Stratifikacijom je očuvan udeo kupovina od oko 15,6%. Deset numeričkih atributa je standardizovano. Mesec, operativni sistem, pregledač, region, izvor posete i tip posetioca kodirani su zasebnim binarnim kolonama. Weekend je već binaran. Transformacije se u svakom koraku uče samo na podacima za obuku.')
block('Izbor SVM modela','RBF jezgro omogućava nelinearnu granicu između klasa. GridSearchCV poredi osam kombinacija parametara C (1 ili 10), gamma (scale ili 0,01) i težina klasa (jednake ili uravnotežene). Kriterijum je prosečna F1 mera za kupovine u trostrukoj stratifikovanoj unakrsnoj validaciji. Ona uzima u obzir i propuštene kupovine i lažne najave kupovine.')
page('Rezultati na test skupu')
block('Koji model bolje prepoznaje kupovine?','Najveći prosečan F1 u validaciji iznosio je 0,653 za C = 10, gamma = 0,01 i uravnotežene težine klasa. Osnovni model koristi C = 1, gamma = scale i jednake težine. Oba modela ocenjena su na istim sesijama koje nisu učestvovale u izboru parametara.')
table(['Model|Tačnost|Preciznost|Odziv|F1|ROC AUC','Osnovni SVM|0,896|0,738|0,516|0,607|0,874','Odabrani SVM|0,872|0,567|0,772|0,654|0,904'])
pic('matrice',195)
block('Šta se promenilo?','Osnovni model prepoznaje 197 od 382 kupovine, a odabrani 295. Broj propuštenih kupovina smanjen je sa 185 na 87. Istovremeno, broj pogrešnih najava kupovine raste sa 70 na 225. Zbog toga je tačnost pala sa 89,55% na 87,22%, dok je F1 porastao sa 0,607 na 0,654.')
block('Zaključak i ograničenja','Prema unapred izabranoj F1 meri prednost ima odabrani SVM. Ako je svaka pogrešna najava skupa, veća preciznost osnovnog modela može biti važnija. Analiza koristi podatke o celoj sesiji, uključujući trajanje posete i vrednost stranica (PageValues). Za procenu tokom posete trebalo bi koristiti samo tada dostupne podatke i proveriti da li je PageValues izračunat isključivo iz ranijih transakcija.')
finish('Izvestaj_za_predaju')
label='KLASIFIKACIJA POSETA    /    PRIPREMA ZA ODBRANU'
d=fitz.open()
page('Kako objasniti postupak')
block('Uvod za usmeno izlaganje','Analizirao sam posete internet prodavnici. Za svaku posetu poznat je ishod, pa je ovo nadgledano učenje sa dve klase. Cilj mi je bio da prepoznam što više kupovina uz prihvatljiv broj pogrešnih najava. Zato sam modele uporedio pomoću F1 mere.')
block('Kako radi SVM?','SVM traži granicu koja razdvaja klase uz što širu marginu. Potporni vektori su primeri koji određuju tu granicu. RBF jezgro meri sličnost na osnovu rastojanja i omogućava zakrivljenu granicu u izvornom prostoru atributa.')
block('Čemu služe parametri?','Veće C povećava kaznu za kršenje margine. Veća gamma sužava oblast uticaja pojedinačnog primera. Opcija balanced povećava težinu grešaka na ređoj klasi. Izbor je C = 10, gamma = 0,01 i balanced. Menjana su tri parametra, pa se poboljšanje ne može pripisati samo jednom.')
block('Zašto standardizacija i kodiranje?','Trajanje u sekundama može brojčano dominirati nad stopom izlaska. StandardScaler oduzima srednju vrednost i deli standardnom devijacijom. Oznake pregledača nemaju prirodan redosled, pa OneHotEncoder pravi posebnu kolonu za svaku kategoriju.')
block('Kako je sačuvan nezavisan test?','Najpre je odvojeno 20% primera. Preostalih 80% podeljeno je na tri dela. Svaka kombinacija trenira se na dva dela i ocenjuje na trećem, tri puta. Pipeline ponovo uči transformacije pri svakoj podeli. Posle 24 provere najbolja kombinacija obučena je na svih 9.764 primera za obuku.')
page('Kako čitati rezultate')
pic('matrice',175)
block('Gde se vide greške?','Redovi su stvarni ishodi, a kolone predviđanja. U desnoj matrici gore levo su 1.834 ispravno prepoznate posete bez kupovine. Gore desno je 225 lažnih najava. Dole levo je 87 propuštenih kupovina, a dole desno 295 prepoznatih.')
block('Kako se dobijaju mere?','Preciznost = 295 / (295 + 225) = 56,73%. Odziv = 295 / (295 + 87) = 77,23%. F1 je harmonijska sredina preciznosti i odziva, odnosno 590 / (590 + 225 + 87) = 0,654. Stalnim predviđanjem klase 0 dobili bismo 84,35% tačnosti i propustili sve kupovine.')
pic('krive',163)
block('Kako tumačiti krive?','Spuštanjem praga obično se povećavaju i odziv i broj lažnih najava. ROC AUC od 0,904 znači da model rangira slučajnu kupovinu iznad slučajne posete bez kupovine u oko 90,4% parova, uz pola boda za izjednačenja.')
finish('Priprema_za_odbranu')
label='USMENO IZLAGANJE    /    OKO 2 MINUTA'
d=fitz.open()
page('Kako sam prepoznao posete sa kupovinom')
block('Šta sam želeo da saznam?','Ispitao sam da li na osnovu ponašanja posetioca, recimo broja pregledanih proizvoda i vremena provedenog na tim stranicama, mogu da prepoznam posetu koja se završila kupovinom. Za svaku posetu već znam ishod. Promenljiva Revenue je 1 za kupovinu i 0 za posetu bez kupovine. Zato je ovo binarna klasifikacija.')
block('Kako sam pripremio podatke?','Od 12.330 zapisa uklonio sam 125 duplikata. Za obuku sam izdvojio 80% podataka, a za test 20%. U oba dela sam zadržao približno isti udeo kupovina, oko 15,6%. Brojčane podatke sam standardizovao da sekunde ne bi imale prevelik uticaj na rastojanje između poseta. Za svaku kategoriju, recimo svaki tip pregledača, napravio sam posebnu kolonu sa vrednostima 0 i 1.')
block('Kako radi SVM?','SVM traži granicu između dve klase uz što širi razmak, koji se zove margina. Primeri koji određuju položaj granice zovu se potporni vektori. Koristio sam RBF jezgro jer ono meri sličnost poseta na osnovu rastojanja i omogućava da granica bude zakrivljena.')
block('Kako sam izabrao model?','Čak i ako bih za svaku posetu rekao da nema kupovine, bio bih u pravu oko 84% vremena, a propustio bih sve kupovine. Zato sam koristio F1 meru koja povezuje preciznost i odziv. Na podacima za obuku uporedio sam osam kombinacija parametara. Svaki put sam model obučavao na dva od tri dela, a proveravao na preostalom. Svaki deo je jednom služio za proveru. Parametar C određuje koliko se kažnjava kršenje margine, a gamma koliko daleko se prostire uticaj jednog primera. Većom težinom za kupovine povećao sam kaznu za propuštenu kupovinu.')
block('Šta pokazuju rezultati na testu?','Najbolji prosečan F1 u proveri dobio sam za C = 10, gamma = 0,01 i veće težine za ređu klasu. Na testu je taj model prepoznao 295 od 382 stvarne kupovine. To je odziv od 77,2%. Od 520 poseta koje je označio kao kupovine, zaista ih se 295 završilo kupovinom. To je preciznost od 56,7%.')
block('Šta zaključujem?','U odnosu na osnovni model prepoznao sam 98 kupovina više, uz 155 dodatnih lažnih najava. F1 je porastao sa 0,607 na 0,654. Izabrao bih ovaj model kad je važno propustiti što manje kupovina. Pošto sam koristio podatke o celoj poseti, za predviđanje tokom posete morao bih da ponovim analizu samo sa podacima dostupnim u tom trenutku.')
finish('Govor_za_odbranu')
