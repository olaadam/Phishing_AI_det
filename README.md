# ZTKiK_phishing: bramka pocztowa wykrywająca phishing (TF-IDF + Naive Bayes / SVM)

Projekt 3: *Phishing and Malicious URL Detection Using TF-IDF and Naive Bayes*.

* **Threat model:** przeciwnik wysyła mamiące e-maile z linkami do domen podszywających się pod banki.
* **Scenariusz:** filtr dla Email Security Gateway: dla każdego e-maila jedna decyzja *phishing / nie phishing*.
* **Kryterium:** F1 > 0.92 przy FPR < 2% (zbiór testowy).
* **Dane:** [Phishing Site URLs](https://www.kaggle.com/datasets/taruntiwarihp/phishing-site-urls) (URL-e, zbiór z zadania)
  i [Phishing Emails](https://www.kaggle.com/datasets/subhajournal/phishingemails) (treści e-maili).

## Pliki

| Plik | Co robi |
|---|---|
| `load_prepare_data.py` | Etap 1: pobiera zbiory z Kaggle (raz, do `data/raw/`) i czyści je. |
| `features.py` | Etap 2: cechy URL-i (TF-IDF + cechy strukturalne + słowa kluczowe) i TF-IDF e-maili. |
| `model_tuning.py` | Etap 3: Naive Bayes i LinearSVC, wybór hiperparametru i progu na walidacji. |
| `gateway.py` | Bramka: łączy ocenę treści i ocenę linków w jedną decyzję. |
| `synthetic_urls.py` | Generator ataków z threat modelu (8 technik podszywania się pod banki) i legalnych URL-i. |
| `main.py` | Etap 4: trenuje i ocenia wszystko, zapisuje `results/` i `models/gateway.joblib`. |
| `demo.py` | Ręczne testowanie bramki w terminalu. |
| `tests/test_project.py` | 35 testów (bez internetu i prawdziwych danych). |

## Uruchomienie

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
python main.py     # ~2 min: pobranie danych (za 1. razem), trening, wyniki, zapis bramki
python demo.py     # wklej e-mail, zakończ linią KONIEC; Ctrl+D kończy
pytest             # testy, ~5 s
```

Pobieranie korzysta z `kagglehub`. Jeśli Kaggle odmówi, ustaw token (`~/.kaggle/kaggle.json`).

## Jak to działa

**1. Dane.** Etykiety: `bad`/`Phishing Email` → 1, `good`/`Safe Email` → 0. Usuwane są puste
teksty, duplikaty i obiekty z dwiema różnymi etykietami. Duplikaty są wykrywane po normalizacji
(małe litery, bez `http://`), żeby ten sam URL nie trafił jednocześnie do treningu i testu.
Zostaje 507 105 URL-i (22,5% phishing) i 17 513 e-maili (37% phishing).
Podział: stratyfikowany 60% trening / 10% walidacja / 30% test.

**2. Cechy URL-a** (dopasowywane tylko na treningu):
* TF-IDF na fragmentach 1–5 znaków (literówki, homoglify, `.php`) i na słowach (`paypal`, `login`);
* 14 cech strukturalnych: długość URL-a / hosta / ścieżki, liczba kropek, `-`, `@`, cyfr, `/`,
  parametrów i subdomen, host będący IP, port, liczba słów kluczowych (`login`, `verify`, `paypal`…).

Schemat (`http://`) jest usuwany, bo w zbiorze treningowym prawie go nie ma.
E-maile: TF-IDF na słowach i parach słów.

**3. Modele.** `MultinomialNB` (`alpha` ∈ 0.01…1) i `LinearSVC` (`C` ∈ 0.1…3). Dla każdej wartości
na walidacji wybierany jest próg przy FPR ≤ 1,5% (zapas do 2%):
* e-maile: próg z najwyższym F1;
* URL-e: próg z najwyższym recall, czyli pełne wykorzystanie budżetu FPR. Przepuszczony link jest
  groźniejszy niż fałszywy alarm: to −654 przepuszczonych URL-i (1566 → 912) za +1060 fałszywych
  alarmów i F1 niższe o 0.005.

Test nie bierze udziału w żadnym wyborze.

**4. Bramka** (`gateway.py`):

```
e-mail ─► treść ─► model e-mail ─► p_treść ────────────────┐
     └─► linki (regex) ─► model URL ─► p najgorszego linku ┴─► regresja logistyczna ─► p > próg ? PHISHING
```

* Wyniki SVM są zamieniane na prawdopodobieństwa (Platt scaling na walidacji).
* Regresja logistyczna uczy się wag (wyszło: treść 0.66, link 0.60). Do nauki bierze:
  * wyniki treści *out-of-fold* (model treści zna swój trening na pamięć);
  * legalne e-maile z doklejonym linkiem z generatora (phishingowym → 1, legalnym → 0). Bez tego
    bramka ignorowała linki, bo w tym korpusie linki w phishingu to zwykłe strony spamowe, a legalne
    e-maile mają ich więcej (stopki list mailingowych);
  * phishingowe e-maile z doklejonym losowym linkiem (→ 1), żeby niewinny link nie był „alibi”
    dla phishingowej treści. Bez tego bramka zaniżała wagę treści i miała 131 FN zamiast 90.
* Próg jest wybierany na walidacji jak w punkcie 3.

**5. Demo** pokazuje werdykt, pewność bramki, ocenę treści, ocenę każdego linku i to, która część
przesądziła o decyzji:

```
WERDYKT: PHISHING
  pewność bramki: 100.0%  (próg 76.7%)
  treść:           84.0%  wkład w decyzję +1.02
  linki (1):              wkład w decyzję +9.22
    100.0%  http://www.paypa1-secure-login.top/verify/account.php
  o decyzji przesądziła głównie: linki
```

## Wyniki (`python main.py`, zbiór testowy)

| Zadanie | Model | F1 | FPR | Kryterium |
|---|---|---|---|---|
| URL (152 132) | Naive Bayes (`alpha=0.01`) | 0.9439 | 1.46% | ✅ |
| URL | LinearSVC (`C=1`), recall 97.3% | **0.9616** | 1.48% | ✅ |
| E-mail (5254) | Naive Bayes (`alpha=0.3`) | 0.9756 | 0.97% | ✅ |
| E-mail | LinearSVC (`C=1`) | 0.9812 | 1.34% | ✅ |
| E-mail | **bramka (treść + linki)**, recall 95.4% | 0.9669 | 1.15% | ✅ |
| E-mail | tylko linki (model URL) | 0.008 | 0.36% | ❌ |

**Ataki z generatora na model URL (LinearSVC):** wykrywa 99–100% każdej techniki (typosquat,
homoglif, subdomena, combosquat, IP, `@`, darmowy hosting, open redirect). Oznacza jednak też
**91% prawdziwych stron banków** ze ścieżkami typu `/logowanie` i 32% losowych legalnych URL-i z
generatora, bo w danych treningowych prawie nie ma legalnych polskich URL-i bankowych. Próg nastawiony
na recall podniósł te odsetki (z 79% i 20%).

**Scenariusze ataków na bramkę** (odsetek oznaczonych jako phishing):

| Scenariusz | Tylko treść | Bramka |
|---|---|---|
| legalny e-mail + link phishingowy (powinien być wykryty) | 2.2% | **49.9%** |
| good-word attack: doklejone „legalne” słowa (powinien być wykryty) | 39.6% | 27.1% |
| good-word attack + link phishingowy (powinien być wykryty) | 40.5% | **81.9%** |
| legalny e-mail + link prawdziwego banku (fałszywy alarm) | 1.8% | 9.1% |

**Wnioski:**
* Kryterium jest spełnione dla obu modeli i dla bramki.
* Na zwykłym teście bramka ma F1 trochę niższe niż sama treść (0.967 vs 0.981; 90 vs 30 FN). Na atakach
  z threat modelu jest wyraźnie lepsza: sama treść przepuszcza 98% e-maili z niewinną treścią i złośliwym linkiem.
* Kompromis bramki: regresja liniowa na dwóch liczbach nie wyrazi reguły „mocna treść wystarcza, a niewinny
  link niczego nie odejmuje”. Augmentacja phishingu zmniejszyła FN (131 → 90) i FP (50 → 38), ale wykrywanie
  ataku samym linkiem spadło z 59.5% do 49.9%.
* Większości przepuszczonych URL-i nie da się wykryć z samego napisu (same domeny, przejęte zwykłe strony,
  część to prawdopodobnie błędne etykiety). Pomogłyby cechy spoza URL-a: wiek domeny, reputacja, treść strony.
* Słabości:
  * doklejanie „legalnych” słów (good-word attack) mocno obniża wykrywalność;
  * fałszywe alarmy na prawdziwych bankach. W praktyce rozwiązuje je allowlista zaufanych domen;
  * artefakt zbioru e-maili: legalna poczta pochodzi z korpusu Enron i list lingwistycznych,
    więc model częściowo rozpoznaje źródło korpusu, a nie phishing.
* We wcześniejszej wersji projektu użyto zbioru PhiUSIIL i otrzymano F1 0.997. W PhiUSIIL wszystkie
  legalne URL-e to strony główne z `https`, więc reguła bez uczenia „ścieżka albo brak https →
  phishing” miała tam FPR 0%. Ten wynik nie był wiarygodny, dlatego projekt używa zbioru z zadania.

## Testy

`tests/test_project.py`:
* wybór progu (F1 i recall) porównany z przeglądem wszystkich progów (30 przypadków);
* cechy URL-a (schemat bez wpływu, IP w hoście vs numer wersji w ścieżce, host po `@`);
* czyszczenie danych (duplikaty, sprzeczne i brakujące etykiety);
* wyciąganie linków i wczytywanie e-maili w demo;
* test końcowy: `main.py` i `demo.py` uruchomione na danych syntetycznych w kopii projektu.
