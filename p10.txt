import warnings
# Suppress deprecation warnings from internal library calls to keep output clean
warnings.filterwarnings("ignore", category=DeprecationWarning)

#10. TIME SERIES ANALYSIS FOR DEMAND FORECASTING
#Aim: Analyze historical demand and produce a forecast for future periods using a time-ordered train/test split
import pandas as pd
import matplotlib.pyplot as plt

# Demand data
data = {
    "Month": ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"],
    "Demand": [120, 135, 150, 145, 160, 175, 180, 190, 185, 200, 215, 225]
}

df = pd.DataFrame(data)

# Calculate 3-month moving average
df["Moving_Average"] = df["Demand"].rolling(window=3).mean()

# Forecast next month
forecast = df["Demand"].tail(3).mean()

print("Demand Data:")
print(df)

print("\nForecasted Demand for Next Month:", round(forecast, 2))

# Graph 1: Actual Demand Trend
plt.figure(figsize=(9, 5))
plt.plot(df["Month"], df["Demand"], marker="o", label="Actual Demand")
plt.title("Monthly Demand Trend")
plt.xlabel("Month")
plt.ylabel("Demand")
plt.legend()
plt.grid(True)
plt.show()

# Graph 2: Actual Demand vs Moving Average
plt.figure(figsize=(9, 5))
plt.plot(df["Month"], df["Demand"], marker="o", label="Actual Demand")
plt.plot(df["Month"], df["Moving_Average"], marker="s", linestyle="--", label="3-Month Moving Average")
plt.title("Demand Trend and Moving Average")
plt.xlabel("Month")
plt.ylabel("Demand")
plt.legend()
plt.grid(True)
plt.show()

# Graph 3: Demand with Forecast
months = df["Month"].tolist() + ["Next Month"]
demands = df["Demand"].tolist() + [forecast]

plt.figure(figsize=(9, 5))
plt.plot(months[:-1], demands[:-1], marker="o", label="Actual Demand")
plt.plot(months[-2:], demands[-2:], marker="o", linestyle="--", label="Forecast")
plt.title("Demand Forecast")
plt.xlabel("Month")
plt.ylabel("Demand")
plt.legend()
plt.grid(True)
plt.show()
