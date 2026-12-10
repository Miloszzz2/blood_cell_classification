"""
Moduł classical_models.py
Autorskie implementacje od zera (MyKNN, DecisionTree, MyRandomForest) oraz
funkcje pomocnicze do trenowania modeli referencyjnych ze scikit-learn (k-NN, SVM, Random Forest).
"""

from collections import Counter
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC


class MyKNN:
    """Własna implementacja klasyfikatora k-Najbliższych Sąsiadów (odległość euklidesowa)."""

    def __init__(self, k: int = 5) -> None:
        if k < 1:
            raise ValueError("Parametr k musi być liczbą całkowitą >= 1.")
        self.k = k
        self.X_train: Optional[np.ndarray] = None
        self.y_train: Optional[np.ndarray] = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "MyKNN":
        """Zapamiętuje zbiór treningowy."""
        self.X_train = np.asarray(X, dtype=np.float64)
        self.y_train = np.asarray(y)
        return self

    def _predict_one(self, x: np.ndarray) -> Any:
        distances = np.linalg.norm(self.X_train - x, axis=1)
        nearest_idx = np.argsort(distances)[: self.k]
        nearest_labels = self.y_train[nearest_idx]
        return Counter(nearest_labels).most_common(1)[0][0]

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Klasyfikuje wszystkie próbki z macierzy X."""
        if self.X_train is None or self.y_train is None:
            raise RuntimeError("Model nie został jeszcze dopasowany (wywołaj fit).")
        X_arr = np.asarray(X, dtype=np.float64)
        return np.array([self._predict_one(x) for x in X_arr])


class _TreeNode:
    """Pojedynczy węzeł drzewa decyzyjnego."""

    def __init__(
        self,
        feature_idx: Optional[int] = None,
        threshold: Optional[float] = None,
        left: Optional["_TreeNode"] = None,
        right: Optional["_TreeNode"] = None,
        value: Optional[Any] = None,
    ) -> None:
        self.feature_idx = feature_idx
        self.threshold = threshold
        self.left = left
        self.right = right
        self.value = value

    @property
    def is_leaf(self) -> bool:
        return self.value is not None


class MyDecisionTree:
    """Własna implementacja drzewa decyzyjnego (kryterium Giniego)."""

    def __init__(
        self,
        max_depth: int = 10,
        min_samples_split: int = 2,
        n_features: Optional[int] = None,
        random_state: Optional[int] = None,
    ) -> None:
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.n_features = n_features
        self.rng = np.random.default_rng(random_state)
        self.root: Optional[_TreeNode] = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "MyDecisionTree":
        """Buduje drzewo rekurencyjnie na danych (X, y)."""
        X_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y)
        total_features = X_arr.shape[1]
        if self.n_features is None or self.n_features > total_features:
            self._max_features = total_features
        else:
            self._max_features = self.n_features
        self.root = self._grow_tree(X_arr, y_arr, depth=0)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Przewiduje klasy dla podanych próbek."""
        if self.root is None:
            raise RuntimeError("Drzewo nie zostało wytrenowane (wywołaj fit).")
        X_arr = np.asarray(X, dtype=np.float64)
        return np.array([self._traverse(x, self.root) for x in X_arr])

    @staticmethod
    def _gini(y: np.ndarray) -> float:
        _, counts = np.unique(y, return_counts=True)
        probs = counts / len(y)
        return float(1.0 - np.sum(probs ** 2))

    def _best_split(
        self, X: np.ndarray, y: np.ndarray, feat_idxs: np.ndarray
    ) -> Tuple[Optional[int], Optional[float]]:
        best_gain = -1.0
        split_idx: Optional[int] = None
        split_thresh: Optional[float] = None
        parent_gini = self._gini(y)
        n_samples = len(y)

        for feat_idx in feat_idxs:
            col = X[:, feat_idx]
            unique_vals = np.unique(col)
            if len(unique_vals) <= 1:
                continue

            # Kandydaci na progi: środki sąsiednich unikalnych wartości (lub kwantyle dla szybkości)
            if len(unique_vals) > 32:
                thresholds = np.quantile(col, np.linspace(0.05, 0.95, 25))
            else:
                thresholds = (unique_vals[:-1] + unique_vals[1:]) / 2.0

            for thresh in thresholds:
                left_mask = col <= thresh
                n_left = int(np.sum(left_mask))
                n_right = n_samples - n_left
                if n_left == 0 or n_right == 0:
                    continue

                child_gini = (
                    (n_left / n_samples) * self._gini(y[left_mask])
                    + (n_right / n_samples) * self._gini(y[~left_mask])
                )
                gain = parent_gini - child_gini
                if gain > best_gain:
                    best_gain = gain
                    split_idx = int(feat_idx)
                    split_thresh = float(thresh)

        return split_idx, split_thresh

    def _grow_tree(self, X: np.ndarray, y: np.ndarray, depth: int) -> _TreeNode:
        n_samples, n_feats = X.shape
        n_labels = len(np.unique(y))

        if depth >= self.max_depth or n_labels == 1 or n_samples < self.min_samples_split:
            most_common = Counter(y).most_common(1)[0][0]
            return _TreeNode(value=most_common)

        feat_idxs = self.rng.choice(n_feats, self._max_features, replace=False)
        best_feat, best_thresh = self._best_split(X, y, feat_idxs)

        if best_feat is None or best_thresh is None:
            most_common = Counter(y).most_common(1)[0][0]
            return _TreeNode(value=most_common)

        left_mask = X[:, best_feat] <= best_thresh
        left_child = self._grow_tree(X[left_mask], y[left_mask], depth + 1)
        right_child = self._grow_tree(X[~left_mask], y[~left_mask], depth + 1)
        return _TreeNode(best_feat, best_thresh, left_child, right_child)

    def _traverse(self, x: np.ndarray, node: _TreeNode) -> Any:
        if node.is_leaf:
            return node.value
        if x[node.feature_idx] <= node.threshold:
            return self._traverse(x, node.left)
        return self._traverse(x, node.right)


class MyRandomForest:
    """Własna implementacja Lasu Losowego (bootstrap próbek + losowe cechy + głosowanie)."""

    def __init__(
        self,
        n_estimators: int = 25,
        max_depth: int = 10,
        min_samples_split: int = 2,
        random_state: int = 42,
    ) -> None:
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.random_state = random_state
        self.trees: List[MyDecisionTree] = []

    def fit(self, X: np.ndarray, y: np.ndarray) -> "MyRandomForest":
        """Trenuje zespół drzew na losowych próbkach bootstrap."""
        X_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y)
        n_samples, n_features = X_arr.shape
        n_sub_features = max(1, int(np.sqrt(n_features)))

        rng = np.random.default_rng(self.random_state)
        self.trees = []

        for i in range(self.n_estimators):
            sample_idxs = rng.choice(n_samples, size=n_samples, replace=True)
            tree = MyDecisionTree(
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split,
                n_features=n_sub_features,
                random_state=self.random_state + i,
            )
            tree.fit(X_arr[sample_idxs], y_arr[sample_idxs])
            self.trees.append(tree)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Agreguje predykcje wszystkich drzew przez głosowanie większościowe."""
        if not self.trees:
            raise RuntimeError("Las losowy nie został wytrenowany (wywołaj fit).")
        tree_preds = np.array([tree.predict(X) for tree in self.trees])
        # tree_preds ma kształt (n_trees, n_samples) -> głosowanie per kolumna
        return np.array(
            [Counter(tree_preds[:, j]).most_common(1)[0][0] for j in range(tree_preds.shape[1])]
        )


def train_knn(
    X_train: np.ndarray,
    y_train: pd.Series,
    X_val: np.ndarray,
    y_val: pd.Series,
    k_values: Tuple[int, ...] = (3, 5, 7, 11, 15),
) -> Tuple[KNeighborsClassifier, Dict[str, Any]]:
    """Dobiera najlepsze k na zbiorze walidacyjnym i zwraca referencyjny model k-NN."""
    best_k = k_values[0]
    best_acc = -1.0
    best_model = None

    for k in k_values:
        model = KNeighborsClassifier(n_neighbors=k)
        model.fit(X_train, y_train)
        acc = float(model.score(X_val, y_val))
        if acc > best_acc:
            best_acc = acc
            best_k = k
            best_model = model

    return best_model, {"best_k": best_k, "val_accuracy": best_acc}


def train_svm(
    X_train: np.ndarray,
    y_train: pd.Series,
    X_val: np.ndarray,
    y_val: pd.Series,
    c_values: Tuple[float, ...] = (0.1, 1.0, 10.0),
) -> Tuple[SVC, Dict[str, Any]]:
    """Trenuje SVM (RBF, class_weight='balanced') i dobiera parametr C na walidacji."""
    best_c = c_values[0]
    best_acc = -1.0
    best_model = None

    for c_val in c_values:
        model = SVC(kernel="rbf", C=c_val, class_weight="balanced", random_state=42)
        model.fit(X_train, y_train)
        acc = float(model.score(X_val, y_val))
        if acc > best_acc:
            best_acc = acc
            best_c = c_val
            best_model = model

    return best_model, {"best_C": best_c, "val_accuracy": best_acc}


def train_random_forest(
    X_train: np.ndarray,
    y_train: pd.Series,
    n_estimators: int = 100,
    max_depth: Optional[int] = 12,
) -> Tuple[RandomForestClassifier, Dict[str, Any]]:
    """Trenuje referencyjny RandomForestClassifier ze scikit-learn."""
    model = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)
    return model, {"n_estimators": n_estimators, "max_depth": max_depth}
