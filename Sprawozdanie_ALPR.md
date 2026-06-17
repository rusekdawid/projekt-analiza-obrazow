# System ALPR – automatyczne rozpoznawanie tablic rejestracyjnych
### Sprawozdanie z projektu z analizy obrazów

---

## Autorzy i podział pracy

| Wykonawca | Zakres prac |
|-----------|-------------|
| **Hania Nużka** | Detekcja tablic (YOLO): przygotowanie danych, trening modelu, dobór parametrów i augmentacji, ocena skuteczności detekcji |
| **Jakub Gałka** | OCR tablic: wycinanie tablic, preprocessing obrazu, implementacja i porównanie trzech silników OCR, metryki skuteczności |
| **Dawid Rusin** | Integracja i analiza: połączenie pełnego pipeline'u, aplikacja demo, analiza błędów, zebranie wyników i opracowanie sprawozdania |

---

## 1. Cel projektu

Celem projektu było zbudowanie kompletnego systemu **ALPR (Automatic License Plate Recognition)**, czyli automatycznego rozpoznawania tablic rejestracyjnych ze zdjęć. System realizuje dwa zadania połączone w jeden potok przetwarzania:

1. **Detekcję** – odnalezienie położenia tablicy rejestracyjnej na zdjęciu.
2. **Rozpoznawanie tekstu (OCR)** – odczytanie numeru rejestracyjnego z wykrytej tablicy.

Efektem końcowym jest działający system przyjmujący zdjęcie pojazdu i zwracający rozpoznany numer rejestracyjny, wraz z aplikacją demonstracyjną oraz analizą skuteczności i błędów.

---

## 2. Zbiór danych

W projekcie wykorzystano publiczny zbiór **CCPD (Chinese City Parking Dataset)** – jeden z największych i najczęściej stosowanych zbiorów do badań nad rozpoznawaniem tablic rejestracyjnych. Do prac użyto reprezentatywnej próbki **3000 zdjęć**.

Cechą szczególną CCPD jest sposób kodowania etykiet **bezpośrednio w nazwie pliku** – nazwa zawiera m.in. współrzędne ramki tablicy, kąty nachylenia oraz indeksy znaków numeru rejestracyjnego. Dzięki temu nie jest wymagany osobny plik z anotacjami, a etykiety detekcji i OCR generowane są automatycznie poprzez parsowanie nazw plików.

**Charakterystyka i podział danych:**

- Liczba przetworzonych zdjęć: **3000** (0 pominiętych).
- Jedna klasa detekcji: `license_plate`.
- Podział na zbiór treningowy i walidacyjny w proporcji ~80/20, co dało **600 zdjęć walidacyjnych**.
- Tablice chińskie: numer składa się ze znaku prowincji (chiński), litery oraz pięciu znaków alfanumerycznych.

---

## 3. Architektura systemu

System ma budowę **dwustopniowego potoku (pipeline)**: najpierw detektor lokalizuje tablicę, następnie moduł OCR odczytuje jej treść. Schemat przepływu danych:

```
   Zdjęcie pojazdu
        │
        ▼
  [1] Detekcja – YOLO11s
   (lokalizacja tablicy,
    wybór ramki o najwyższej
    pewności)
        │
        ▼
  [2] Wycięcie tablicy
   (kadrowanie do obszaru
    bounding boxa)
        │
        ▼
  [3] Preprocessing (opcjonalny)
   (skalowanie, kontrast,
    odszumianie, binaryzacja)
        │
        ▼
  [4] OCR – PaddleOCR (model chiński)
   (rozpoznanie znaków tablicy)
        │
        ▼
  [5] Normalizacja tekstu
   (usunięcie spacji, wielkie litery,
    filtrowanie dozwolonych znaków)
        │
        ▼
   Rozpoznany numer rejestracyjny
```

**Organizacja plików projektu:**

- `Analiza_obrazow_projekt.ipynb` – główny notatnik (Google Colab) zawierający cały kod: przygotowanie danych, trening i ocenę detektora, implementację i porównanie OCR, integrację pipeline'u, analizę błędów oraz aplikację demo.
- `best.pt` – wytrenowane wagi modelu detekcji YOLO11s.
- `ccpd_3000_sample.zip` – próbka danych CCPD (3000 zdjęć).
- `app.py` – aplikacja demonstracyjna (generowana z notatnika) uruchamiana w Streamlit.

Środowiskiem wykonawczym był **Google Colab** (GPU NVIDIA Tesla T4). Dane oraz wagi modelu przechowywane są na Dysku Google, co umożliwia powtarzalne uruchomienie bez konieczności każdorazowego trenowania modelu.

---

## 4. Część 1 – Detekcja tablic (YOLO)

### 4.1. Metoda

Do detekcji tablic wykorzystano model **YOLO11s** z biblioteki Ultralytics – jednostopniowy detektor obiektów oferujący bardzo dobry kompromis między szybkością a dokładnością. Zadanie zostało sprowadzone do detekcji **jednej klasy** (`license_plate`).

Etykiety treningowe (współrzędne ramek) wygenerowano automatycznie z nazw plików CCPD, przeliczając je na format wymagany przez YOLO (znormalizowane współrzędne środka oraz szerokość i wysokość ramki).

### 4.2. Parametry treningu

| Parametr | Wartość |
|----------|---------|
| Model bazowy | YOLO11s |
| Liczba epok | 15 |
| Liczba klas | 1 (`license_plate`) |
| Sprzęt | NVIDIA Tesla T4 (Google Colab) |
| Czas treningu | ok. 15 minut |
| Augmentacja | wbudowana w Ultralytics (m.in. mozaika, Blur, MedianBlur, CLAHE, konwersja do szarości) |

### 4.3. Wyniki detekcji

Model osiągnął bardzo wysoką skuteczność na zbiorze walidacyjnym (600 zdjęć):

| Metryka | Wartość |
|---------|---------|
| Precision | **1.000** |
| Recall | **1.000** |
| **mAP@0.5** | **0.995** |
| mAP@0.5:0.95 | **0.735** |

**Interpretacja:** model praktycznie bezbłędnie lokalizuje tablice (mAP@0.5 ≈ 0.995, pełny Precision i Recall). Niższa wartość mAP@0.5:0.95 (0.735) wynika z surowszego kryterium tej metryki, które wymaga bardzo dokładnego dopasowania ramki przy rosnących progach IoU – jest to typowe i nie wpływa negatywnie na dalszy etap OCR, ponieważ wykryte ramki są wystarczająco dokładne, aby poprawnie wykadrować tablicę.

Tak wysokie wyniki są charakterystyczne dla zbioru CCPD – tablice są na zdjęciach wyraźne i dobrze widoczne, a zadanie detekcji jednej klasy jest stosunkowo proste dla nowoczesnego detektora.

---

## 5. Część 2 – Rozpoznawanie tekstu (OCR)

### 5.1. Metoda

Po wykryciu tablicy obszar jest kadrowany i przekazywany do modułu OCR. Przebadano i porównano **trzy silniki OCR**:

- **EasyOCR** (modele `ch_sim` + `en`),
- **PaddleOCR** (model chiński, z klasyfikacją kąta obrotu),
- **Tesseract** (z obsługą języka chińskiego `chi_sim` + `eng`).

Dla zapewnienia porównywalności wyników zastosowano wspólną funkcję **normalizacji tekstu**: zamianę na wielkie litery, usunięcie spacji oraz odfiltrowanie znaków spoza dozwolonego zbioru (litery, cyfry, chińskie znaki prowincji). Poprawność liczona jest jako **dokładne dopasowanie** całego odczytanego numeru do etykiety (exact match).

### 5.2. Preprocessing

Zaimplementowano i przetestowano szereg wariantów wstępnego przetwarzania wyciętej tablicy, m.in.:

- brak przetwarzania (obraz oryginalny),
- filtr bilateralny (odszumianie z zachowaniem krawędzi),
- filtr medianowy,
- binaryzacja metodą Otsu,
- skalowanie ×2,
- wyostrzanie (sharpen),
- CLAHE (adaptacyjne wyrównanie histogramu),
- progowanie adaptacyjne.

Dla Tesseracta zastosowano dodatkowo dedykowany tor przetwarzania (skalowanie, CLAHE, filtr bilateralny, binaryzacja Otsu, dodanie marginesu) oraz testowanie kilku trybów segmentacji strony z wyborem najlepszego kandydata według heurystyki dopasowanej do struktury chińskiej tablicy.

### 5.3. Wyniki – porównanie silników OCR

Porównanie przeprowadzono na próbce 100 tablic wyciętych przez detektor:

| Silnik OCR | Preprocessing | Dokładność |
|------------|---------------|-----------|
| **PaddleOCR** | brak | **0.94** |
| **PaddleOCR** | bilateralny | 0.92 |
| EasyOCR | brak | 0.00 |
| EasyOCR | Otsu | 0.00 |
| Tesseract | brak | 0.00 |
| Tesseract | Otsu | 0.00 |
| Tesseract | bilateralny | 0.00 |

**Wniosek kluczowy:** spośród trzech silników **jedynie PaddleOCR** radzi sobie z chińskimi tablicami CCPD, osiągając do **94%** poprawnych odczytów. EasyOCR i Tesseract uzyskały **0%** – mimo dobrej detekcji nie potrafią poprawnie odczytać chińskiego znaku prowincji ani całego numeru (np. zamiast całej tablicy zwracają pojedyncze, błędne znaki). PaddleOCR z modelem chińskim jest więc jedynym sensownym wyborem dla tego zbioru i został użyty w docelowym pipeline.

### 5.4. Wyniki – wpływ preprocessingu na PaddleOCR

| Preprocessing | Dokładność |
|---------------|-----------|
| brak (oryginał) | **0.94** |
| bilateralny | 0.92 |
| medianowy | 0.85 |
| Otsu | 0.81 |
| skalowanie ×2 | 0.70 |
| wyostrzanie | 0.47 |
| CLAHE | 0.31 |
| progowanie adaptacyjne | 0.00 |

**Wniosek:** PaddleOCR osiąga najlepsze wyniki na **obrazie oryginalnym** (bez przetwarzania). Każda forma preprocessingu pogarsza skuteczność, a operacje silnie modyfikujące obraz (CLAHE, progowanie adaptacyjne) wręcz drastycznie ją obniżają. Wynika to z faktu, że model PaddleOCR był trenowany na naturalnych obrazach, a agresywne przetwarzanie usuwa informacje, na których model bazuje. Jest to istotna i nieoczywista obserwacja – w przypadku nowoczesnych, gotowych modeli OCR „mniej znaczy więcej".

---

## 6. Część 3 – Integracja i analiza błędów

### 6.1. Pełny pipeline end-to-end

Zintegrowano oba moduły w jeden potok: **zdjęcie → detekcja YOLO → wycięcie tablicy → PaddleOCR → numer**. W przypadku wykrycia wielu tablic wybierana jest ramka o najwyższej pewności detekcji.

### 6.2. Wyniki całego systemu

Ewaluację przeprowadzono na **pełnym zbiorze walidacyjnym (600 zdjęć)** przy użyciu PaddleOCR bez preprocessingu:

| Wskaźnik | Wartość |
|----------|---------|
| Łącznie obrazów | 600 |
| Poprawnie rozpoznanych | **568 (94,7%)** |
| Błędnych | 32 (5,3%) |

System end-to-end osiąga **94,7% poprawnych odczytów** całego numeru rejestracyjnego, co jest bardzo dobrym wynikiem dla pełnego potoku łączącego detekcję i OCR.

### 6.3. Analiza błędów

Zbadano, czy błędy korelują z cechami obrazu zakodowanymi w nazwach plików CCPD (rozmiar tablicy, kąt nachylenia):

| Cecha | Odczyty poprawne | Odczyty błędne |
|-------|------------------|----------------|
| Średnie pole tablicy | 25 096 px² | 26 517 px² |
| Średnie pochylenie poziome | 91,2° | 92,8° |

**Wniosek:** wbrew intuicji błędy **nie są wyraźnie powiązane** z rozmiarem tablicy ani kątem jej nachylenia – tablice błędnie odczytane mają średnio nawet nieco większe pole, a różnica w pochyleniu jest minimalna. Oznacza to, że za pozostałe ~5% błędów odpowiadają inne czynniki, przede wszystkim:

- **mylące, podobne znaki** (np. zbliżone kształtem cyfry i litery),
- lokalne pogorszenie jakości obrazu (rozmycie, odbicia światła, zabrudzenia tablicy),
- pojedyncze, trudne przypadki spoza typowego rozkładu danych.

Jest to wartościowy wniosek metodyczny: skuteczność systemu ogranicza już nie detekcja czy ogólna jakość kadru, lecz subtelne, lokalne trudności w odczycie pojedynczych znaków.

---

## 7. Aplikacja demonstracyjna

Przygotowano interaktywną aplikację demo w technologii **Streamlit**, która umożliwia wgranie zdjęcia pojazdu i prezentuje:

- oryginalne zdjęcie z naniesioną ramką detekcji,
- wycięty obraz tablicy,
- odczytany numer rejestracyjny.

Aplikacja korzysta z wytrenowanego modelu YOLO11s oraz PaddleOCR. Ze względu na uruchamianie w środowisku Google Colab, dostęp publiczny zrealizowano przez tunel **Cloudflare (cloudflared)**, który okazał się stabilniejszy od początkowo testowanego localtunnel (problemy z ładowaniem zasobów aplikacji).

**Ograniczenie aplikacji:** model działa wyłącznie w dziedzinie, na której był trenowany – rozpoznaje **chińskie tablice w stylu zbioru CCPD**. Dla tablic z innych krajów (np. polskich) detekcja zwraca „brak detekcji", ponieważ model nigdy nie widział takich przykładów. Rozszerzenie systemu na inne formaty wymagałoby dotrenowania na odpowiednim zbiorze.

---

## 8. Wnioski

1. **Detekcja jest zadaniem łatwym, OCR – trudnym.** YOLO11s osiąga niemal idealną detekcję (mAP@0.5 = 0,995), natomiast to etap rozpoznawania znaków decyduje o końcowej skuteczności systemu.
2. **Wybór silnika OCR ma kluczowe znaczenie.** Dla chińskich tablic CCPD jedynie PaddleOCR daje użyteczne wyniki (94%), podczas gdy EasyOCR i Tesseract całkowicie zawodzą (0%).
3. **Agresywny preprocessing szkodzi.** Najlepsze wyniki PaddleOCR osiąga na obrazie oryginalnym; przetwarzanie wstępne pogarsza skuteczność.
4. **Cały system działa skutecznie** – pełny pipeline osiąga 94,7% poprawnych odczytów na 600 zdjęciach walidacyjnych.
5. **Błędy mają charakter lokalny.** Nie wynikają z rozmiaru tablicy ani kąta, lecz z trudności w odczycie pojedynczych, mylących znaków.
6. **Główne ograniczenie to dziedzina danych** – system jest wyspecjalizowany w tablicach CCPD i wymagałby dotrenowania dla innych formatów.

**Możliwe kierunki rozwoju:** dotrenowanie modeli na zbiorze tablic europejskich/polskich, korekta perspektywy tablicy przed OCR, dotrenowanie (fine-tuning) modelu OCR pod konkretny format oraz rozbudowa analizy błędów o ocenę na poziomie pojedynczych znaków.

---

## 9. Instrukcja replikacji

1. Otworzyć notatnik `Analiza_obrazow_projekt.ipynb` w Google Colab (zalecane środowisko z GPU).
2. Uruchomić pierwszą komórkę instalacyjną (ustala wersje bibliotek, w tym NumPy 1.26.4 wymagany przez PaddleOCR), a następnie **zrestartować środowisko** i ponownie uruchomić tę komórkę jako pierwszą.
3. Zamontować Dysk Google i rozpakować zbiór `ccpd_3000_sample.zip`.
4. Uruchamiać komórki kolejno: przygotowanie danych → wczytanie/trening modelu YOLO → moduły OCR → integracja i analiza.
5. Model można wczytać z gotowych wag `best.pt` (trening jest wtedy pomijany) lub wytrenować od nowa (~15 min na GPU T4).
6. Aplikację demo uruchamia ostatnia komórka (Streamlit + tunel Cloudflare); link do aplikacji pojawia się w logach komórki.

**Wymagane biblioteki:** ultralytics (YOLO11), paddleocr / paddlepaddle, easyocr, pytesseract, opencv-python, numpy 1.26.4, pandas, matplotlib, streamlit.

---

*Dokument podsumowuje pełny przebieg prac nad systemem ALPR oraz uzyskane wyniki. Zgodnie z wymaganiami nie zawiera przeklejonego kodu źródłowego – opisuje architekturę rozwiązania i najważniejsze elementy. Kod źródłowy znajduje się w dołączonym notatniku.*
