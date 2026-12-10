# Przewodnik Krok po Kroku (TODO) – Klasyfikacja Leukocytów
### Przedmiot: Języki programowania w analizie danych (WMI UJ)

Ten plik to Twoja interaktywna checklista. Obejmuje praktyczne techniki: **progowanie Otsu**, **macierz korelacji Pearsona**, **redukcję wymiarowości PCA (2D)** oraz sieć **MobileNetV2 z optymalizatorem AdamW** w PyTorch.

---

## 📅 ETAP 1 (Tydzień 1): Środowisko, Pobranie i Podział Danych

### Zadanie 1.1: Środowisko wirtualne i biblioteki
- [x] Otwórz terminal w folderze projektu: `~/Documents/blood_cell_classification`.
- [x] Utwórz wirtualne środowisko `.venv`:
  ```bash
  uv venv --python 3.13
  source .venv/bin/activate
  ```
- [x] Zainstaluj biblioteki z `requirements.txt`.
- [x] Uruchom Jupyter / VS Code z kernelem `.venv`.

### Zadanie 1.2: Pobranie zbioru PBC z Kaggle
- [x] Pobierz zbiór PBC (`unclesamulus/blood-cells-image-dataset`).
- [x] Sprawdź obecność 4 folderów: `neutrophil` (3329), `eosinophil` (3117), `lymphocyte` (1214), `monocyte` (1420).

### Zadanie 1.3: Inspekcja danych i wizualizacja
- [x] Zlicz liczbę plików w każdej klasie.
- [x] Narysuj wykres słupkowy liczebności (`seaborn.barplot`).
- [x] Wyświetl siatkę $4 \times 5$ przykładowych obrazów komórek za pomocą `plt.subplots`.
- [x] Zaobserwuj kluczowe cechy: różowe ziarnistości eozynofili, wielopłatowe jądro neutrofili, zwarte okrągłe jądro limfocytów, nerkowate jądro monocytów.

### Zadanie 1.4: Stratyfikowany podział Train / Val / Test (70% / 15% / 15%)
- [x] Wykonaj podział za pomocą `train_test_split(..., stratify=y, random_state=42)`.
- [x] Zapisz listy plików do `data/processed/train.csv`, `val.csv`, `test.csv`.

---

## 📅 ETAP 2 (Tydzień 2): Progowanie Otsu i Ekstrakcja Cech

### Zadanie 2.1: Progowanie Otsu do wykrywania jądra
- [x] W `src/image_processing.py` zaimplementowano `load_image` oraz `segment_nucleus` (progowanie Otsu na kanale zielonym).
- [x] Przetestowano działanie progowania na przykładowym obrazie w `notebooks/02_ekstrakcja_cech.ipynb`.

### Zadanie 2.2: Ekstrakcja cech z obrazu
- [x] Zaimplementowano w `src/feature_extraction.py` oraz w `notebooks/02_ekstrakcja_cech.ipynb`:
  - **Cechy geometryczne jądra (Otsu)**: `area`, `perimeter`, `circularity`.
  - **Cechy barwne (NumPy)**: `mean_R`, `mean_G`, `mean_B`, `std_R`, `mean_H`, `mean_S`.
  - **Cechy tekstury GLCM (skimage)**: `glcm_contrast`, `glcm_homogeneity`.

### Zadanie 2.3: Zapis do pliku CSV
- [x] Wygenerowano i zapisano `data/features/features_train.csv` (6356 wierszy).
- [ ] Uruchom nową Sekcję 4 w `notebooks/02_ekstrakcja_cech.ipynb`, aby zapisać brakujące `data/features/features_val.csv` oraz `data/features/features_test.csv`.

---

## 📅 ETAP 3 (Tydzień 3): Macierz Korelacji Pearsona i PCA (2D)

### Zadanie 3.1: Statystyki opisowe i wykresy pudełkowe
- [x] W `notebooks/03_analiza_statystyczna_pca.ipynb` obliczono średnie cech dla każdej klasy (`df.groupby('label')[...].mean()`).
- [x] Narysowano wykresy pudełkowe (`sns.boxplot`) dla `circularity` oraz `glcm_contrast`.

### Zadanie 3.2: Macierz korelacji Pearsona
- [x] Obliczono korelację cech (`numeric_cols.corr(method='pearson')`).
- [x] Narysowano mapę ciepła (`sns.heatmap(corr, annot=True, cmap='coolwarm')`).

### Zadanie 3.3: PCA – Redukcja do 2 wymiarów
- [x] Znormalizowano cechy za pomocą `StandardScaler`.
- [x] Dopasowano `PCA(n_components=2)` i narysowano wykres rozrzutu 2D z kolorami klas leukocytów.

---

## 📅 ETAP 4 (Tydzień 4): Modele Klasyczne (k-NN, SVM, Random Forest)
*(Kod gotowy w `src/classical_models.py` oraz `notebooks/04_klasyczne_modele.ipynb` – uruchom komórki po wygenerowaniu `features_val.csv` i `features_test.csv`)*

### Zadanie 4.1: Przygotowanie danych
- [ ] Uruchom wczytanie `features_train.csv`, `features_val.csv`, `features_test.csv` i skalowanie `StandardScaler` w `notebooks/04_klasyczne_modele.ipynb`.

### Zadanie 4.2: Implementacja i Trening Modeli
- [ ] Przetestuj własną klasę `MyKNN` i porównaj jej wynik z `KNeighborsClassifier` ze `scikit-learn`.
- [ ] Przetestuj własne `MyDecisionTree` / `MyRandomForest` i porównaj z `RandomForestClassifier` ze `scikit-learn` (oraz wygeneruj wykres ważności cech `results/wykresy/feature_importance_rf.png`).
- [ ] Wytrenuj `SVC(kernel='rbf', class_weight='balanced')` z doborem parametru `C`.

### Zadanie 4.3: Wyniki i zapis modeli
- [ ] Sprawdź Accuracy na zbiorze testowym i zapisz modele do `results/models/*.joblib`.

---

## 📅 ETAP 5 (Tydzień 5): MobileNetV2 i Optymalizator AdamW w PyTorch
*(Kod gotowy w `src/deep_models.py` oraz `notebooks/05_siec_neuronowa.ipynb`)*

### Zadanie 5.1: Przygotowanie danych
- [ ] Uruchom utworzenie `LeukocyteDataset` oraz `DataLoader` (224x224 px, augmentacja dla train, normalizacja ImageNet).

### Zadanie 5.2: Definicja modelu z transfer learningiem
- [ ] Załaduj `mobilenet_v2` z zamrożonymi warstwami `features` i nową warstwą wyjściową na 4 klasy.

### Zadanie 5.3: Trening z optymalizatorem AdamW
- [ ] Przeprowadź trening z `torch.optim.AdamW` i `CrossEntropyLoss` na `mps` / `cpu`.
- [ ] Zapisz najlepsze wagi do `results/models/mobilenet_v2_best.pt` oraz krzywe uczenia do `results/wykresy/learning_curves.png`.

---

## 📅 ETAP 6 (Tydzień 6): Porównanie Wyników i Raport
*(Kod gotowy w `src/visualization.py` oraz `notebooks/06_porownanie_wynikow.ipynb`)*

### Zadanie 6.1: Zestawienie skuteczności (Accuracy i Macro F1)
- [ ] Uruchom `notebooks/06_porownanie_wynikow.ipynb`, aby zapisać tabelę porównawczą do `results/tabele/model_comparison.csv` i wykres `results/wykresy/model_accuracy_comparison.png`.

### Zadanie 6.2: Macierze Pomyłek i Analiza Błędów
- [ ] Wygeneruj siatkę 2x2 znormalizowanych macierzy pomyłek (`results/wykresy/confusion_matrices_comparison.png`) oraz przykłady błędnych predykcji.

### Zadanie 6.3: Raport końcowy
- [ ] Uzupełnij odpowiedzi na pytania badawcze P1–P5 w Sekcji 5 notatnika `notebooks/06_porownanie_wynikow.ipynb` na podstawie uzyskanych wyników.
