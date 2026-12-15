from pathlib import Path
from time import perf_counter

import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "splits.npz"

K = 25
METRIC = "cosine"
WEIGHTS = "distance"
EPSILON = 1e-12


class KNNFromScratch:
    """K-Nearest Neighbors classifier implemented with NumPy."""

    def __init__(self, n_neighbors=25):
        self.n_neighbors = n_neighbors
        self.X_train = None
        self.y_train = None
        self.train_norms = None

    def fit(self, X, y):
        self.X_train = np.asarray(X, dtype=np.float64)
        self.y_train = np.asarray(y)
        self.train_norms = np.linalg.norm(self.X_train, axis=1)
        return self

    def _predict_one(self, x):
        x_norm = np.linalg.norm(x)
        denominators = self.train_norms * x_norm

        similarities = np.divide(
            self.X_train @ x,
            denominators,
            out=np.zeros_like(self.train_norms),
            where=denominators != 0,
        )
        similarities = np.clip(similarities, -1.0, 1.0)
        distances = 1.0 - similarities  # cosine distance

        # Get the indices of the K smallest distances.
        neighbor_indices = np.argpartition(
            distances, self.n_neighbors - 1
        )[: self.n_neighbors]
        neighbor_indices = neighbor_indices[
            np.argsort(distances[neighbor_indices])
        ]

        neighbor_distances = distances[neighbor_indices]
        neighbor_labels = self.y_train[neighbor_indices]

        # Match distance-weighted KNN behavior for exact matches:
        # only zero-distance neighbors vote when any are present.
        exact_matches = neighbor_distances <= EPSILON
        if np.any(exact_matches):
            labels, counts = np.unique(
                neighbor_labels[exact_matches], return_counts=True
            )
            return labels[np.argmax(counts)]

        weights = 1.0 / np.maximum(neighbor_distances, EPSILON)
        class_scores = {
            label: weights[neighbor_labels == label].sum()
            for label in np.unique(neighbor_labels)
        }
        return max(class_scores, key=class_scores.get)

    def predict(self, X):
        X = np.asarray(X, dtype=np.float64)
        return np.asarray([self._predict_one(row) for row in X])


def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"{DATA_PATH} not found. Run the image preprocessing notebook first."
        )

    data = np.load(DATA_PATH, allow_pickle=True)
    X_train = np.concatenate((data["X_train"], data["X_val"]), axis=0)
    y_train = np.concatenate((data["y_train"], data["y_val"]), axis=0)
    X_test, y_test = data["X_test"], data["y_test"]

    # 1) Our NumPy implementation
    scratch = KNNFromScratch(n_neighbors=K)
    start = perf_counter()
    scratch.fit(X_train, y_train)
    scratch_fit_time = perf_counter() - start

    start = perf_counter()
    scratch_predictions = scratch.predict(X_test)
    scratch_predict_time = perf_counter() - start
    scratch_accuracy = accuracy_score(y_test, scratch_predictions)

    # 2) Scikit-learn implementation with the same selected settings
    sklearn_model = KNeighborsClassifier(
        n_neighbors=K, metric=METRIC, weights=WEIGHTS
    )
    start = perf_counter()
    sklearn_model.fit(X_train, y_train)
    sklearn_fit_time = perf_counter() - start

    start = perf_counter()
    sklearn_predictions = sklearn_model.predict(X_test)
    sklearn_predict_time = perf_counter() - start
    sklearn_accuracy = accuracy_score(y_test, sklearn_predictions)

    print("========== KNN FROM SCRATCH vs SCIKIT-LEARN ==========")
    print(f"Training samples: {len(y_train)}")
    print(f"Test samples: {len(y_test)}")
    print(f"Features per image: {X_train.shape[1]}")
    print(f"Settings: k={K}, metric={METRIC}, weights={WEIGHTS}")
    print()
    print(f"NumPy KNN accuracy:       {scratch_accuracy:.4f}")
    print(f"Scikit-learn accuracy:   {sklearn_accuracy:.4f}")
    print(f"Accuracy difference:     {abs(scratch_accuracy - sklearn_accuracy):.4f}")
    print()
    print(f"NumPy fit time:          {scratch_fit_time:.6f} sec")
    print(f"NumPy predict time:      {scratch_predict_time:.6f} sec")
    print(f"Sklearn fit time:        {sklearn_fit_time:.6f} sec")
    print(f"Sklearn predict time:    {sklearn_predict_time:.6f} sec")
    print()
    print("Predictions identical:", np.array_equal(scratch_predictions, sklearn_predictions))


if __name__ == "__main__":
    main()
