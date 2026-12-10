"""
Skrypt do automatycznego pobrania zbioru PBC z Kaggle
i skopiowania 4 wybranych klas leukocytów do data/raw/.
"""

import os
import shutil
from pathlib import Path

try:
    import kagglehub
except ImportError:
    print("Brak biblioteki kagglehub. Zainstaluj ją wpisując: pip install kagglehub")
    exit(1)

# Ścieżka docelowa w projekcie
PROJECT_ROOT = Path(__file__).resolve().parent.parent
TARGET_DIR = PROJECT_ROOT / "data" / "raw"
TARGET_DIR.mkdir(parents=True, exist_ok=True)

TARGET_CLASSES = ["neutrophil", "eosinophil", "lymphocyte", "monocyte"]

print("1. Pobieranie zbioru PBC z Kaggle...")
download_path = kagglehub.dataset_download("unclesamulus/blood-cells-image-dataset")
print(f"   Zbiór pobrany do pamięci podręcznej: {download_path}")

download_root = Path(download_path)

print("\n2. Kopiowanie 4 wybranych klas do data/raw/ ...")
copied_counts = {}

# Szukamy folderów o nazwach z TARGET_CLASSES
for class_name in TARGET_CLASSES:
    dest_class_dir = TARGET_DIR / class_name
    dest_class_dir.mkdir(exist_ok=True)

    # Znajdź folder źródłowy w pobranym zbiorze
    matching_dirs = [p for p in download_root.rglob(class_name) if p.is_dir()]

    if matching_dirs:
        src_dir = matching_dirs[0]
        images = list(src_dir.glob("*.jpg")) + list(src_dir.glob("*.jpeg")) + list(src_dir.glob("*.png"))
        
        print(f"   Kopiowanie {class_name} ({len(images)} obrazów)...")
        for img in images:
            shutil.copy2(img, dest_class_dir / img.name)
            
        copied_counts[class_name] = len(images)
    else:
        print(f"   [Ostrzeżenie] Nie znaleziono folderu {class_name} w pobranych danych!")

print("\n3. Podsumowanie pobierania:")
total = 0
for cls, count in copied_counts.items():
    print(f"   - {cls}: {count} obrazów")
    total += count

print(f"\nSukces! Łącznie {total} obrazów w {TARGET_DIR}")
