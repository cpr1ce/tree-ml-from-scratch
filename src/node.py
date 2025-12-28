class Node:
    def __init__(self, *, prediction=None, feature=None, threshold=None, left=None, right=None):
        # Prediction to Make
        self.prediction = prediction
        # Feature to Split
        self.feature = feature
        # Splitting Threshold
        self.threshold = threshold
        # Left / Right Values
        self.left = left
        self.right = right

    @property
    def is_leaf(self):
        return self.prediction is not None