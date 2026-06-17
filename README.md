# System ALPR – automatyczne rozpoznawanie tablic rejestracyjnych

Projekt z analizy obrazów. System wykrywa tablicę rejestracyjną na zdjęciu (detektor **YOLO11s**)
i odczytuje jej numer (**PaddleOCR**). Całość zrealizowana jako potok:

```
zdjęcie → YOLO (detekcja) → wycięcie tablicy → PaddleOCR (OCR) → numer rejestracyjny
```

## Autorzy

| Wykonawca | Zakres prac |
|-----------|-------------|
| **Hania Nużka** | Detekcja tablic (YOLO) – dane, trening, dobór parametrów, ocena skuteczności |
| **Jakub Gałka** | OCR – preprocessing, implementacja i porównanie silników OCR, metryki |
| **Dawid Rusin** | Integracja pipeline'u, aplikacja demo, analiza błędów, sprawozdanie |

## Wyniki (skrót)

- **Detekcja YOLO11s:** mAP@0.5 = **0.995**, Precision = 1.000, Recall = 1.000 (600 zdjęć walidacyjnych).
- **OCR:** PaddleOCR **94%** poprawnych odczytów; EasyOCR i Tesseract – 0% (nie radzą sobie z chińskimi tablicami CCPD).
- **Cały system end-to-end:** **94,7%** poprawnie rozpoznanych numerów (568/600).

Pełne omówienie w pliku **`Sprawozdanie_ALPR.docx`**.

## Zawartość repozytorium

| Plik | Opis |
|------|------|
| `Analiza_obrazow_projekt.ipynb` | Główny notatnik (Google Colab) – cały kod: dane, trening, OCR, integracja, analiza, demo |
| `analiza_obrazów/best.pt` | Wytrenowane wagi modelu detekcji YOLO11s |
| `Sprawozdanie_ALPR.docx` | Sprawozdanie z projektu |
| `README.md` | Ten plik |

## Dane

Wykorzystano zbiór **CCPD (Chinese City Parking Dataset)** – próbkę 3000 zdjęć.
Plik z danymi (`ccpd_3000_sample.zip`, ~210 MB) nie jest dołączony do repozytorium ze względu na
limit rozmiaru plików GitHuba. Zbiór CCPD dostępny jest publicznie:
**https://github.com/detectRecog/CCPD**

## Jak uruchomić

1. Otworzyć `Analiza_obrazow_projekt.ipynb` w **Google Colab** (zalecane środowisko z GPU).
2. Uruchomić pierwszą komórkę instalacyjną (ustawia m.in. NumPy 1.26.4 wymagany przez PaddleOCR),
   następnie zrestartować środowisko i uruchomić tę komórkę ponownie jako pierwszą.
3. Zamontować Dysk Google i rozpakować zbiór danych CCPD.
4. Uruchamiać komórki kolejno: przygotowanie danych → wczytanie/trening YOLO → OCR → integracja i analiza.
5. Model można wczytać z dołączonych wag `best.pt` (trening pomijany) lub wytrenować od nowa (~15 min na GPU T4).
6. Aplikację demo (Streamlit) uruchamia ostatnia komórka – link pojawia się w jej logach.

## Wykorzystane technologie

Ultralytics YOLO11 · PaddleOCR · EasyOCR · Tesseract · OpenCV · NumPy · pandas · Matplotlib · Streamlit
