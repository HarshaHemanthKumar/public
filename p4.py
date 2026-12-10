import warnings
# Suppress deprecation warnings from internal library calls to keep output clean
warnings.filterwarnings("ignore", category=DeprecationWarning)

# 4. DESCRIPTIVE STATISTICS ON BUSINESS DATASETS
import pandas as pd
import matplotlib.pyplot as plt

df = pd.DataFrame({
    "Sales": [1200, 1500, 1800, 2000, 2200, 2500, 2700, 3000, 3200, 5000],
    "Advertising": [100, 120, 130, 150, 160, 180, 190, 210, 230, 300]
})

print("Mean:", df["Sales"].mean())
print("Median:", df["Sales"].median())
print("Mode:", df["Sales"].mode().tolist())
print("Range:", df["Sales"].max() - df["Sales"].min())
print("Variance:", df["Sales"].var())
print("Standard deviation:", df["Sales"].std())
print("\nQuartiles:\n", df["Sales"].quantile([.25, .50, .75]))

q1 = df["Sales"].quantile(.25); q3 = df["Sales"].quantile(.75)

print("IQR:", q3 - q1)
print("Skewness:", df["Sales"].skew())
print("Kurtosis:", df["Sales"].kurt())
print("Coefficient of variation (%):", df["Sales"].std() / df["Sales"].mean() * 100)
print("\nCovariance:\n", df.cov())
print("\nCorrelation:\n", df.corr())

plt.boxplot(df["Sales"])
plt.title("Box Plot of Sales")
plt.ylabel("Sales")
plt.show()

plt.hist(df["Sales"], bins=5, edgecolor="black")
plt.title("Histogram of Sales")
plt.show()
