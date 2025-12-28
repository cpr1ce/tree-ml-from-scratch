import pandas as pd
import numpy as np

from util import majority_class, candidate_thresholds, gini


class DecisionStump:
    """ A Single Decision Stump Classifier """
    def __init__(self):
        self.feature_index = None
        self.threshold = None
        self.left_pred = None
        self.right_pred = None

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
        if isinstance(X, pd.DataFrame):
            X = X.values
        if isinstance(y, pd.DataFrame):
            y = y.values.ravel()

        n, dim = X.shape

        feature_ids = np.arange(dim)
        score, split = self._best_split(X, y, feature_ids)

        if split is None:
            self.feature_index = 0
            self.threshold = float("inf")
            pred = majority_class(y)
            self.left_pred = pred
            self.right_pred = pred
            return

        j, t = split
        col = X[:, j]
        left = col <= t
        right = ~left

        self.feature_index = j
        self.threshold = t
        self.left_pred = majority_class(y[left])
        self.right_pred = majority_class(y[right])

    def predict(self, X):
        if isinstance(X, pd.DataFrame):
            X = X.values
        
        col = X[:, self.feature_index]
        return np.where(col <= self.threshold, self.left_pred, self.right_pred)
