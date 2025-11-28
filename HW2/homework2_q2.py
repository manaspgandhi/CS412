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
    # This is the same as Q1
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
  
def my_train_test(method, X, y, pi, k):
    errors = []
    # Implement your code to construct the list of errors here
    # Do NOT change the return statement
    #     
    for i in range(k):
        indices = np.arange(len(y))
        np.random.shuffle(indices)
        train_indices = indices[:int(pi * len(y))]
        test_indices = indices[int(pi * len(y)):]
        X_train, X_test = X[train_indices], X[test_indices]
        y_train, y_test = y[train_indices], y[test_indices]
        
        model = get_model(method)
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        error = np.mean(y_pred != y_test)
        errors.append(error)
    

    return np.array(errors)