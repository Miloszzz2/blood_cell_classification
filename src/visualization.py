"""
Moduł visualization.py
Generowanie i zapisywanie wykresów (300 DPI) do folderu results/wykresy/.
"""

from pathlib import Path
from typing import Dict, List, Optional
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


def _save_if_requested(save_path: Optional[str]) -> None:
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches="tight")


def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: List[str],
    title: str,
    save_path: Optional[str] = None,
) -> None:
    """Rysuje i opcjonalnie zapisuje znormalizowaną macierz pomyłek."""
    plt.figure(figsize=(7, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt=".2f",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        vmin=0.0,
        vmax=1.0,
    )
    plt.title(title)
    plt.ylabel("Rzeczywista klasa")
    plt.xlabel("Przewidziana klasa")
    plt.tight_layout()
    _save_if_requested(save_path)
    plt.show()


def plot_multiple_confusion_matrices(
    cms: Dict[str, np.ndarray],
    class_names: List[str],
    save_path: Optional[str] = None,
) -> None:
    """Rysuje wszystkie macierze pomyłek obok siebie w siatce 2x2."""
    fig, axes = plt.subplots(2, 2, figsize=(13, 10))
    axes_flat = axes.ravel()

    for idx, (model_name, cm) in enumerate(cms.items()):
        if idx >= len(axes_flat):
            break
        sns.heatmap(
            cm,
            ax=axes_flat[idx],
            annot=True,
            fmt=".2f",
            cmap="Blues",
            xticklabels=class_names,
            yticklabels=class_names,
            vmin=0.0,
            vmax=1.0,
        )
        axes_flat[idx].set_title(model_name, fontsize=13, fontweight="bold")
        axes_flat[idx].set_ylabel("Rzeczywista klasa")
        axes_flat[idx].set_xlabel("Przewidziana klasa")

    plt.suptitle("Porównanie Znormalizowanych Macierzy Pomyłek (Zbiór Testowy)", fontsize=15)
    plt.tight_layout()
    _save_if_requested(save_path)
    plt.show()


def plot_pca_scatter(
    pca_df: pd.DataFrame,
    title: str = "Wizualizacja Skupisk Leukocytów w Przestrzeni PCA (2D)",
    save_path: Optional[str] = None,
) -> None:
    """Rysuje wykres rozrzutu PC1 vs PC2 z podziałem na 4 klasy leukocytów."""
    plt.figure(figsize=(10, 7))
    sns.scatterplot(
        x="PC1",
        y="PC2",
        hue="Typ Leukocytu",
        data=pca_df,
        alpha=0.7,
        palette="tab10",
    )
    plt.title(title)
    plt.legend(bbox_to_anchor=(1.05, 1), loc="upper left")
    plt.tight_layout()
    _save_if_requested(save_path)
    plt.show()


def plot_feature_importance(
    feature_names: List[str],
    importances: np.ndarray,
    title: str = "Ważność Cech (Random Forest)",
    save_path: Optional[str] = None,
) -> None:
    """Rysuje poziomy wykres słupkowy ważności cech."""
    order = np.argsort(importances)
    sorted_names = [feature_names[i] for i in order]
    sorted_vals = importances[order]

    plt.figure(figsize=(9, 6))
    plt.barh(sorted_names, sorted_vals, color="#2a7b88")
    plt.title(title)
    plt.xlabel("Ważność cechy (spadek nieczystości Giniego)")
    plt.tight_layout()
    _save_if_requested(save_path)
    plt.show()


def plot_learning_curves(
    history: Dict[str, List[float]],
    save_path: Optional[str] = None,
) -> None:
    """Rysuje krzywe uczenia (Loss oraz Accuracy dla train i val)."""
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    axes[0].plot(epochs, history["train_loss"], marker="o", label="Train Loss")
    axes[0].plot(epochs, history["val_loss"], marker="s", label="Val Loss")
    axes[0].set_title("Krzywa Funkcji Straty (CrossEntropyLoss)")
    axes[0].set_xlabel("Epoka")
    axes[0].set_ylabel("Loss")
    axes[0].legend()

    axes[1].plot(epochs, [a * 100 for a in history["train_acc"]], marker="o", label="Train Accuracy")
    axes[1].plot(epochs, [a * 100 for a in history["val_acc"]], marker="s", label="Val Accuracy")
    axes[1].set_title("Krzywa Dokładności (Accuracy)")
    axes[1].set_xlabel("Epoka")
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].legend()

    plt.tight_layout()
    _save_if_requested(save_path)
    plt.show()
