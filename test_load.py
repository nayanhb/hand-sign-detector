import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix



data = np.load("hand_sign.npz")

X = data["X"]
y = data["y"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=67,
    stratify=y
)

model = KNeighborsClassifier(n_neighbors=5)
model.fit(X_train, y_train)
predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

cm = confusion_matrix(y_test, predictions)

print(f"Accuracy: {accuracy * 100:.2f}%")
print(f"Confusion: \n{cm}")

print("Training:", X_train.shape, y_train.shape)
print("Testing:", X_test.shape, y_test.shape)

print("X:", X.shape)
print("y:", y.shape)
print(np.unique(y, return_counts=True))

joblib.dump(model,"hand_sign_knn.pkl")