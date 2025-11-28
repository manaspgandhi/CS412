import numpy as np
from collections import Counter
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

# Training data
X_train = np.array([
    [1.0, 0.5],
    [2.0, 1.2],
    [2.5, 2.0],
    [3.0, 2.0],
    [1.5, 2.0],
    [2.3, 3.0],
    [1.2, 1.9],
    [0.8, 1.0]
])
y_train = np.array([1, 1, 1, 1, -1, -1, -1, -1])

# Test data
X_test = np.array([
    [2.7, 2.7],
    [2.5, 1.0],
    [1.5, 2.5],
    [1.2, 1.0]
])
y_test = np.array([1, 1, -1, -1])

# (a) k=1 Nearest Neighbor
knn1 = KNeighborsClassifier(n_neighbors=1, metric='euclidean')
knn1.fit(X_train, y_train)
y_pred1 = knn1.predict(X_test)
error1 = 1 - accuracy_score(y_test, y_pred1)

# (b) k=3 Nearest Neighbor with majority voting
knn3 = KNeighborsClassifier(n_neighbors=3, metric='euclidean')
knn3.fit(X_train, y_train)
y_pred3 = knn3.predict(X_test)
error3 = 1 - accuracy_score(y_test, y_pred3)

def linear_classifier(x1, x2):
    a, b, c = -1, -1, 2.5  #f(x) = -x1 - x2 + 2.5
    return 1 if (a*x1 + b*x2 + c) >= 0 else -1

linear_train_predicted = np.array([linear_classifier(x[0], x[1]) for x in X_train])
linear_train_error = 1 - accuracy_score(y_train, linear_train_predicted)

linear_test_predicted = np.array([linear_classifier(x[0], x[1]) for x in X_test])
test_error = 1 - accuracy_score(y_test, linear_test_predicted)

# Print results
print("(a) k=1 Testing Error:", error1)
print("(b) k=3 Testing Error:", error3)
print("\n(c) Linear Classifier Results:")
print("Training predictions:", train_pred)
print("Testing predictions:", test_pred)
print("Training Error:", train_error)
print("Testing Error:", test_error)
print("Classifier coefficients: a = -1, b = -1, c = 2.5")
print("Decision function: f(x) = -x1 - x2 + 2.5")

# Additional output showing predictions
print("\nDetailed Predictions:")
print("\nk=1 Predictions:", y_pred1)
print("k=3 Predictions:", y_pred3)
print("Linear Classifier Test Predictions:", test_pred)