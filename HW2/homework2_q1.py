import random
import math
import numpy as np
from xgboost import XGBClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn import datasets

# Do not import any other libraries

def get_model(method):
    model = None
    # Implement your code to return the appropriate model with the specified parameters here
    # Do NOT change the return statement
    if method == "DecisionTreeClassifier":
        model = DecisionTreeClassifier(max_depth=10, random_state=42)
    elif method == "GaussianNB":
        model = GaussianNB()
    elif method == "LogisticRegression":
        model = LogisticRegression(penalty='l2', solver='lbfgs', random_state=42, multi_class='multinomial')
    elif method == "RandomForestClassifier":
        model = RandomForestClassifier(max_depth=15, n_estimators=250, random_state=42)
    elif method == "XGBClassifier":
        model = XGBClassifier(max_depth=7, random_state=42)
    else:
        raise ValueError("Invalid method")

    return model

def get_splits(n, k, seed):
    splits = None
    # Implement your code to construct the splits here
    # Do NOT change the return statement
    indices = list(range(n))  # Keep original order without shuffling
    split_sizes = []
    base_size = n // k
    remainder = n % k
    for i in range(k):
        split_sizes.append(base_size + 1 if i < remainder else base_size)
    splits = []
    current = 0
    for size in split_sizes:
        splits.append(indices[current:current + size])
        current += size
    return splits

def my_cross_val(method, X, y, splits):
    errors = []
    # Implement your code to construct the list of errors here
    # Do NOT change the return statement
    X = np.array(X)
    y = np.array(y)
  
    for test_indices in splits:
        train_indices = [i for i in range(len(y)) if i not in test_indices]
        X_train = X[train_indices]
        y_train = y[train_indices]
        X_test = X[test_indices]
        y_test = y[test_indices]

        model = get_model(method)
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        error = np.sum(y_pred != y_test) / len(y_test)
        errors.append(error)

    return np.array(errors)