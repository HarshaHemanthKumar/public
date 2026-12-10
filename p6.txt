import warnings
# Suppress deprecation warnings from internal library calls to keep output clean
warnings.filterwarnings("ignore", category=DeprecationWarning)

# 6. LOGISTIC REGRESSION FOR CUSTOMER CHURN ANALYSIS
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report, ConfusionMatrixDisplay

df = pd.DataFrame({
    "Tenure": [2, 5, 12, 24, 3, 36, 8, 18, 4, 30, 10, 40, 6, 22, 15, 2, 28, 35, 7, 20],
    "MonthlyCharges": [80, 75, 60, 55, 90, 45, 85, 50, 95, 48, 70, 40, 88, 52, 65, 92, 47, 42, 78, 58],
    "SupportCalls": [5, 4, 2, 1, 6, 0, 5, 2, 7, 1, 3, 0, 6, 1, 2, 7, 1, 0, 4, 2],
    "Churn": [1, 1, 0, 0, 1, 0, 1, 0, 1, 0, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0]
})

X = df[["Tenure", "MonthlyCharges", "SupportCalls"]]
y = df["Churn"]

scaler = StandardScaler()
X = scaler.fit_transform(X)

Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=.25, random_state=42, stratify=y)

model = LogisticRegression().fit(Xtr, ytr)
pred = model.predict(Xte)

print("Accuracy:", accuracy_score(yte, pred))
print("Precision:", precision_score(yte, pred))
print("Recall:", recall_score(yte, pred))
print("F1:", f1_score(yte, pred))
print("\nConfusion Matrix:\n", confusion_matrix(yte, pred))
print("\nClassification Report:\n", classification_report(yte, pred))

ConfusionMatrixDisplay.from_predictions(yte, pred)
plt.title("Customer Churn Confusion Matrix")
plt.show()

new = pd.DataFrame({"Tenure": [4], "MonthlyCharges": [90], "SupportCalls": [5]})
print("Churn probability:", model.predict_proba(scaler.transform(new))[0, 1])
