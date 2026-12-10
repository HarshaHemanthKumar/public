import warnings
# Suppress deprecation warnings from internal library calls to keep output clean
warnings.filterwarnings("ignore", category=DeprecationWarning)

# 7. DECISION TREE CLASSIFIER FOR BUSINESS DECISION SUPPORT
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score, classification_report

df = pd.DataFrame({
    "Age": [22, 25, 28, 35, 42, 45, 52, 55, 23, 30, 38, 48, 60, 27, 33, 50, 41, 29, 58, 36],
    "Income": [25, 30, 35, 45, 55, 60, 70, 80, 28, 40, 50, 65, 90, 32, 42, 75, 58, 38, 85, 48],
    "PreviousPurchases": [1, 2, 2, 4, 5, 6, 7, 8, 1, 3, 4, 6, 9, 2, 3, 7, 5, 2, 8, 4],
    "Response": [0, 0, 0, 1, 1, 1, 1, 1, 0, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1]
})

X = df[["Age", "Income", "PreviousPurchases"]]
y = df["Response"]

Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=.25, random_state=42, stratify=y)

model = DecisionTreeClassifier(criterion="gini", max_depth=3, random_state=42).fit(Xtr, ytr)
pred = model.predict(Xte)

print("Accuracy:", accuracy_score(yte, pred))
print("\nClassification Report:\n", classification_report(yte, pred))

plt.figure(figsize=(12, 7))
plot_tree(model, feature_names=X.columns, class_names=["No", "Yes"], filled=True)
plt.title("Decision Tree for Customer Response")
plt.show()

new = pd.DataFrame({"Age": [40], "Income": [60], "PreviousPurchases": [5]})
print("Prediction:", "Will Respond" if model.predict(new)[0] else "Will Not Respond")
