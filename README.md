# Tree ML From Scratch

A from-scratch implementation of Random Forest classifier in Python, including decision stumps and decision trees.

## Overview

This project demonstrates the internals of ensemble learning by implementing:
- **Decision Stump**: Single-split classifier + Gini Impurity
- **Decision Tree**: Recursive binary tree classifier with configurable depth
- **Random Forest**: Ensemble of decision trees with bootstrap aggregation

## Project Structure

```
├── src/
│   ├── node.py              # Tree node structure
│   ├── util.py              # Helper functions
│   └── tree/
│       ├── decision_stump.py    # Single decision split
│       ├── decision_tree.py     # Full decision tree
│       └── random_forest.py     # Ensemble classifier
├── decision-stump.ipynb     # Decision stump demo
├── decision-tree.ipynb      # Decision tree demo
├── random-forest.ipynb      # Random forest demo
└── requirements.txt         # Dependencies
```

## Installation

```bash
uv pip install -r requirements.txt
```

## Usage

Each notebook implements the following:

### Decision Stump
```python
from src.tree.decision_stump import DecisionStump

stump = DecisionStump()
stump.fit(X_train, y_train)
predictions = stump.predict(X_test)
```

### Decision Tree
```python
from src.tree.decision_tree import DecisionTree

tree = DecisionTree(
    max_depth=5,
    min_samples_split=2,
    max_features=None,
    random_state=42
)
tree.fit(X_train, y_train)
predictions = tree.predict(X_test)
```

### Random Forest
```python
from src.tree.random_forest import RandomForest

forest = RandomForest(
    n_trees=100,
    max_depth=5,
    min_samples_split=2,
    max_features='sqrt',
    random_state=42
)
forest.fit(X_train, y_train)
predictions = forest.predict(X_test)
```
