# Klasyfikacja Typów Leukocytów (PBC)

Projekt badawczo-analityczny realizowany w ramach przedmiotu *„Języki programowania w analizie danych”*.

Porównanie klasycznych metod uczenia maszynowego (ekstrakcja cech geometrycznych, barwnych i GLCM + k-NN, SVM, Random Forest) oraz sieci konwolucyjnej MobileNetV2 (transfer learning) na obrazach mikroskopowych 4 typów leukocytów:
- Neutrofile (3 329 obrazów)
- Eozynofile (3 117 obrazów)
- Limfocyty (1 214 obrazów)
- Monocyty (1 420 obrazów)

## Struktura Katalogów
- `data/` – dane wejściowe: `raw/`, `processed/` (train/val/test) oraz wygenerowane tabele cech `features/`.
- `notebooks/` – zeszyty Jupyter do eksperymentów krok po kroku (01–06).
- `src/` – moduły pomocnicze w Pythonie (`image_processing.py`, `feature_extraction.py`, `classical_models.py`, `deep_models.py`, `visualization.py`).
- `results/` – wygenerowane wykresy 300 DPI, tabele z wynikami oraz zapisane modele.
- `TODO.md` – interaktywna lista zadań krok po kroku z instrukcjami dla Ciebie.

## Szybki Start
1. Aktywuj wirtualne środowisko:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```
2. Uruchom JupyterLab:
   ```bash
   jupyter lab
   ```
3. Otwórz `notebooks/01_analiza_danych.ipynb` i postępuj zgodnie z przewodnikiem w `TODO.md`.
