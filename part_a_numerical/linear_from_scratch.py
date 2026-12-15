# bonus 2: implementation from scratch
import numpy as np


class LinearRegressionGD:

    def __init__(self, learning_rate=0.05, n_iterations=4000):
        self.learning_rate = learning_rate
        self.n_iterations = n_iterations
        self.weights = None
        self.bias = 0.0
        self.loss_history = []

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        n_samples, n_features = X.shape
        self.weights = np.zeros(n_features)
        self.bias = 0.0
        self.loss_history = []

        for _ in range(self.n_iterations):
            y_pred = X @ self.weights + self.bias
            error = y_pred - y
            grad_w = (2 / n_samples) * (X.T @ error)
            grad_b = (2 / n_samples) * error.sum()
            self.weights -= self.learning_rate * grad_w
            self.bias -= self.learning_rate * grad_b
            self.loss_history.append(float(np.mean(error ** 2)))
        return self

    def predict(self, X):
        return np.asarray(X, dtype=float) @ self.weights + self.bias
