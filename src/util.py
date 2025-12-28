from collections import Counter
import numpy as np

def gini(y):
    """ Calculate the Gini impurity """
    if len(y) == 0:
        return 0

    counts = Counter(y)
    n = len(y)

    return 1 - sum(((c / n) ** 2 for c in counts.values()))

def candidate_thresholds(col):
    """ Calculates the midpoint between consecutive unique values in a sorted array. """
    uniq = np.unique(col)
    uniq.sort()
    return (uniq[:-1] + uniq[1:]) / 2

def majority_class(y):
    """ Calculates the majority class of an array. """
    counts = Counter(y)
    max_count = max(counts.values())
    winners = [k for k, v in counts.items() if v == max_count]
    return min(winners)