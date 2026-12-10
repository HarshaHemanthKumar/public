import warnings
# Suppress deprecation warnings from internal library calls to keep output clean
warnings.filterwarnings("ignore", category=DeprecationWarning)

# 5. LINEAR REGRESSION FOR SALES PREDICTION
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

df = pd.DataFrame({
    "Advertising": [10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130, 140, 150, 160, 170, 180, 190, 200],
    "Sales": [25, 32, 35, 42, 48, 51, 57, 62, 68, 72, 78, 81, 88, 94, 99, 105, 111, 116, 123, 128]
})

X = df[["Advertising"]]
y = df["Sales"]

Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=.2, random_state=42)

model = LinearRegression().fit(Xtr, ytr)
pred = model.predict(Xte)

mse = mean_squared_error(yte, pred)

print("Regression equation: Sales = %.2f + %.2f*Advertising" % (model.intercept_, model.coef_[0]))
print("MAE:", mean_absolute_error(yte, pred))
print("MSE:", mse)
print("RMSE:", np.sqrt(mse))
print("R2:", r2_score(yte, pred))

plt.scatter(yte, pred)
plt.xlabel("Actual Sales")
plt.ylabel("Predicted Sales")
plt.title("Actual vs Predicted Sales")
plt.plot([yte.min(), yte.max()], [yte.min(), yte.max()], linestyle="--")
plt.show()

print("Prediction for advertising=125:", model.predict(pd.DataFrame({"Advertising": [125]}))[0])
