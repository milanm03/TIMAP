Python 3.12 ili noviji.
Instalacija: python -m pip install -r requirements.txt
Pokretanje: python 02_Kod/domaci4.py
Zatvoriti prozor svakog grafikona za nastavak. Za rad bez prozora u PowerShell-u: $env:MPLBACKEND='Agg'
Alternativno otvoriti 02_Kod/domaci4.ipynb i pokrenuti ćelije redom; sveska već sadrži rezultate.

Rešenje poredi SVM, Gaussov Naivni Bajes i logističku regresiju na istom test skupu. Parametri se biraju trostrukom stratifikovanom validacijom na trening skupu, prema F1 meri klase kupovina.
Skripta obnavlja grafikone i CSV tabele u 03_Rezultati. Indeks u predikcije.csv je indeks zapisa u originalnom CSV-u od nule, bez zaglavlja. Klasa 1 označava kupovinu.
Izveštaj za predaju ima dve strane i nalazi se u 04_Dokumentacija/Izvestaj_za_predaju.pdf.

Za obnovu izvršene sveske: python notebook_build.py
Za obnovu PDF dokumentacije: python docs_build.py (dodatno: python -m pip install PyMuPDF; koristi Arial iz C:/Windows/Fonts).
Skup i izvor su u 01_Podaci. Potrebno je potvrditi da ovaj skup nije korišćen na računskim vežbama, kako zahteva tekst zadatka.
