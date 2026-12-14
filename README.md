# Leukocyte Classification on the PBC Dataset

Comparing classical machine learning on hand-crafted image features (k-NN, SVM, Random Forest) with a transfer-learned convolutional network (MobileNetV2) for classifying **4 types of white blood cells** in microscope images.

## Dataset

[PBC blood cell image dataset on Kaggle](https://www.kaggle.com/datasets/unclesamulus/blood-cells-image-dataset). Four leukocyte classes are used:

| Class | Images |
|---|---|
| Neutrophil | 3,329 |
| Eosinophil | 3,117 |
| Monocyte | 1,420 |
| Lymphocyte | 1,214 |
| **Total** | **9,080** |

The data is split with stratification into **train 6,356 / validation 1,362 / test 1,362** (70/15/15, `random_state=42`). The split is saved in `data/processed/{train,val,test}.csv` so every notebook uses the same samples.

## Approach

Two pipelines are compared on the same split:

1. **Hand-crafted features + classical models.** An Otsu threshold on the green channel builds a mask. The mask covers most of the cell, not only the nucleus. From each image, 11 features are extracted:
   - geometry: `area`, `perimeter`, `circularity`
   - color: `mean_R`, `mean_G`, `mean_B`, `std_R`, `mean_H`, `mean_S`
   - texture (GLCM): `glcm_contrast`, `glcm_homogeneity`

   The features are standardized with a `StandardScaler` fitted on the training set only. The models are:
   - **k-NN**: a from-scratch implementation (`MyKNN`) compared with scikit-learn's `KNeighborsClassifier`; `k` is chosen on the validation set
   - **Random Forest**: a from-scratch decision tree and forest (`MyDecisionTree`, `MyRandomForest`) compared with scikit-learn's `RandomForestClassifier`
   - **SVM**: RBF kernel, `class_weight='balanced'`; `C` is chosen on the validation set
2. **MobileNetV2 (transfer learning, PyTorch).** ImageNet-pretrained weights, with the feature extractor frozen so only the new 4-class head is trained (5,124 of 2,228,996 parameters). Training uses 224×224 images, ImageNet normalization, augmentation on train (horizontal/vertical flip, rotation ±15°), `AdamW` (lr=1e-3, weight decay=1e-2), `CrossEntropyLoss`, and 8 epochs. The checkpoint with the best validation accuracy is kept.

## Results (held-out test set, 1,362 images)

| Model | Accuracy (%) | Macro F1 (%) | Precision Macro (%) | Recall Macro (%) |
|---|---|---|---|---|
| MobileNetV2 (AdamW) | **94.49** | **93.35** | 93.71 | 93.04 |
| SVM (RBF) | 89.72 | 88.66 | 87.88 | 89.61 |
| Random Forest (sklearn) | 86.27 | 85.48 | 84.74 | 86.46 |
| Random Forest (MyRF) | 85.83 | 85.13 | 86.16 | 84.31 |
| k-NN (MyKNN) | 82.89 | 82.30 | 82.87 | 81.83 |

Source: `results/tabele/model_comparison.csv`. A majority-class baseline would score 36.64%.

- `MyKNN` and scikit-learn k-NN agree on 98.53% of test predictions (82.89% vs 82.16%).
- The from-scratch random forest (25 trees, depth 10) comes within 0.44 points of scikit-learn's (100 trees, depth 12).
- MobileNetV2 made 75 errors on the test set, and SVM made 140.
- Validation accuracy for MobileNetV2 went from 83.99% (epoch 1) to 95.45% (epoch 8). The learning curves show no overfitting.

![Model accuracy comparison](results/wykresy/model_accuracy_comparison.png)
![Confusion matrices](results/wykresy/confusion_matrices_comparison.png)
![Learning curves](results/wykresy/learning_curves.png)
![Random Forest feature importance](results/wykresy/feature_importance_rf.png)

### Takeaways

- **Size and color dominate hand-crafted features.** Random Forest relies most on `area` (0.191), `mean_S` (0.155) and `std_R` (0.130). Monocytes are on average almost 2× larger than lymphocytes (17,061 vs 9,251 px).
- **Segmentation is the bottleneck for geometry.** The Otsu mask covers most of the cell rather than just the nucleus, which weakens shape features such as circularity.
- **Transfer learning wins clearly.** MobileNetV2 with a frozen backbone (only 5,124 trainable parameters, 8 epochs) beats the best classical model (SVM, 89.72%) by +4.77 p.p. and cuts test errors from 140 to 75 (−46%).
- **Custom implementations are correct.** MyKNN and MyRF land within 1 p.p. of their scikit-learn counterparts.
- **Hardest classes: monocytes and lymphocytes.** They are the two smallest classes and reach 90% recall even with MobileNetV2. The most common error is monocyte → eosinophil (8.0% on average).

## Project structure

```
data/
  processed/      train/val/test split (file paths + labels)
  features/       extracted 11-feature tables per split
notebooks/
  01_analiza_danych.ipynb            EDA, class balance, stratified split
  02_ekstrakcja_cech.ipynb           Otsu threshold, feature extraction
  03_analiza_statystyczna_pca.ipynb  descriptive stats, Pearson correlation, PCA (2D)
  04_klasyczne_modele.ipynb          MyKNN, MyRandomForest, sklearn RF, SVM
  05_siec_neuronowa.ipynb            MobileNetV2 + AdamW
  06_porownanie_wynikow.ipynb        test-set comparison, confusion matrices, error analysis
src/
  image_processing.py     image loading, Otsu threshold on the green channel
  feature_extraction.py   geometry / color / GLCM features
  classical_models.py     MyKNN, MyDecisionTree, MyRandomForest + sklearn wrappers
  deep_models.py          PyTorch dataset, MobileNetV2, train/eval loops
  visualization.py        plots (confusion matrices, PCA, feature importance, learning curves)
scripts/
  download_data.py        downloads the PBC dataset from Kaggle and copies the 4 classes to data/raw/
results/
  wykresy/  tabele/       plots (300 DPI) and the results table
```

## Getting started

```bash
git clone https://github.com/Miloszzz2/blood_cell_classification.git
cd blood_cell_classification
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python scripts/download_data.py   # needs Kaggle credentials for kagglehub
jupyter lab                       # run notebooks 01 → 06 in order
```

## Tech stack

Python 3.13 · NumPy · pandas · OpenCV · scikit-image · scikit-learn · PyTorch / torchvision · Matplotlib · seaborn

## Limitations

- Only 4 white blood cell classes: neutrophil, eosinophil, monocyte, and lymphocyte.
- MobileNetV2 is used with a frozen backbone. `notebooks/05_siec_neuronowa.ipynb` builds it with `freeze_extractor=True`, so only the new 4-class head is trained (5,124 of 2,228,996 parameters).
- One stratified train/val/test split (`random_state=42`). No cross-validation.
- `segment_nucleus` in `src/image_processing.py` is an Otsu threshold on the green channel. The mask covers most of the cell, not just the nucleus, so area and circularity describe the whole cell.
- Some rows in `data/features/*.csv` have identical values for every feature and different file names: 4 pairs in train, 1 validation row that matches a train row, and 3 test rows that match train rows. One of those test matches has a different label (`EO_225902` eosinophil vs `BNE_191112` neutrophil). The images are not in the repo, so these are possible duplicates, not verified.

## License

MIT. Copyright (c) 2026 Miłosz. See [LICENSE](LICENSE).


