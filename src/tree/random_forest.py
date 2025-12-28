import math
import numpy as np
import pandas as pd

from src.util import majority_class
from src.tree.decision_tree import DecisionTree


class RandomForest:

    def __init__(self, n_trees=100, max_depth=5, min_samples_split=2, max_features="sqrt", random_state=42):
        self.n_trees = n_trees
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.max_features = max_features
        self.rng = np.random.default_rng(random_state)
        self.trees = []

    def _resolve_max_features(self, d):
        """Resolve the number of features to sample based on the strategy."""
        if self.max_features == 'sqrt':
            return max(1, int(d ** 0.5))
        if self.max_features == 'log2':
            return max(1, int(math.log2(d)))
        # Fallback to 'all'
        if isinstance(self.max_features, int):
            return min(self.max_features, d)
        return d  # Use all features as fallback
    
    def fit(self, X, y):
        if isinstance(X, pd.DataFrame):
            X = X.values
        if isinstance(y, pd.DataFrame):
            y = y.values.ravel()

        n, dim = X.shape
        self.trees = []
        m = self._resolve_max_features(dim)

        for _ in range(self.n_trees):
            # Bootstrap sample
            bagging_indices = self.rng.integers(0, n, size=n)
            Xbag = X[bagging_indices]
            ybag = y[bagging_indices]

            tree = DecisionTree(
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split,
                max_features=m,
                random_state=int(self.rng.integers(0, 1e9))
            )
            tree.fit(Xbag, ybag)
            self.trees.append(tree)
    
    def predict(self, X):
        if isinstance(X, pd.DataFrame):
            X = X.values
        # Aggregate predictions from each tree
        preds = np.vstack([tree.predict(X) for tree in self.trees])
        n_trees, n_samples = preds.shape

        final = np.empty(n_samples) # Create an Empty Array
        for i in range(n_samples):
            final[i] = majority_class(preds[:, i]) # Populate Each Index with the Majority Class
        return final