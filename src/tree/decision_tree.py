import pandas as pd
import numpy as np 

from src.util import majority_class, gini, candidate_thresholds
from src.node import Node

class DecisionTree:
    
    def __init__(self, max_depth, min_samples_split, max_features, random_state=42):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.max_features = max_features # Max Number of Features to Consider, the Output from resolve_max_features()
        self.rng = np.random.default_rng(random_state) # Random State for Reproducibility
        self.root = None

    def _get_feature_subset(self, dim):
        if self.max_features is None: # Use All Features
            return np.arange(dim)
        m = self.max_features
        if isinstance(m, float): # If percentage, convert to absolute
            m = max(1, int(m * dim))
        # Return Choices 
        return self.rng.choice(dim, size=m, replace=False)

    def _best_split(self, X, y, feature_ids):
        """ Find the Best Split of a Decision Stump"""
        n, d = X.shape

        # Set Highest Possible Score
        best_score = float("inf")
        best = None

        # Iterate over Features
        for j in feature_ids:
            col = X[:, j]
            for t in candidate_thresholds(col):
                # Get Values to the Left and Right
                left = col <= t
                right = ~left

                if left.sum() == 0 or right.sum() == 0:
                    continue

                y_left = y[left]
                y_right = y[right]

                score = (len(y_left)/n) * gini(y_left) + (len(y_right)/n) * gini(y_right)

                if score < best_score:
                    best_score = score
                    best = (j, t)

        return best_score, best

    def fit(self, X, y):
        self.root = self._build(X, y, 0)

    def _build(self, X, y, depth):
        if isinstance(X, pd.DataFrame):
            X = X.values
        if isinstance(y, pd.DataFrame):
            y = y.values.ravel()

        n, dim = X.shape

        # Stopping Rules
        if (
            depth >= self.max_depth or 
            n < self.min_samples_split or
            len(np.unique(y)) == 1
        ):
            return Node(prediction=majority_class(y))
        
        # Find Best Split
        feature_ids = self._get_feature_subset(dim) # NOW: Use Subset from _get_feature_subset()
        score, split = self._best_split(X, y, feature_ids)

        if split is None:
            return Node(prediction=majority_class(y))
        
        j, t = split
        col = X[:, j]
        left_mask = col <= t
        right_mask = ~left_mask

        # If degenerate don't continue
        if left_mask.sum() == 0 or right_mask.sum() == 0:
            return Node(prediction=majority_class(y))
        
        # Recursion
        left_child = self._build(X[left_mask], y[left_mask], depth + 1)
        right_child = self._build(X[right_mask], y[right_mask], depth + 1)

        return Node(feature=j, left=left_child, right=right_child, threshold=t)

    def _predict_one(self, x):
        node = self.root
        while not node.is_leaf:
            if x[node.feature] <= node.threshold:
                node = node.left
            else:
                node = node.right
        
        return node.prediction
    
    def predict(self, X):
        if isinstance(X, pd.DataFrame):
            X = X.values

        return np.array([self._predict_one(x) for x in X])
