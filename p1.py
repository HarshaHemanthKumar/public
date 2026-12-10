# 1. INTRODUCTION TO BUSINESS ANALYTICS TOOLS AND DATASET HANDLING
import warnings
# Suppress deprecation warnings from internal library calls to keep output clean
warnings.filterwarnings("ignore", category=DeprecationWarning)

import pandas as pd

file_name = "retail_sales.csv"
try:
    df = pd.read_csv(file_name)
except FileNotFoundError:
    data = {
        "Date": ["2026-01-05","2026-01-07","2026-01-10","2026-01-15",
                 "2026-01-18","2026-01-20","2026-01-25","2026-01-28"],
        "Product": ["Laptop","Mouse","Keyboard","Laptop","Monitor","Mouse","Keyboard","Laptop"],
        "Category": ["Electronics","Accessories","Accessories","Electronics",
                     "Electronics","Accessories","Accessories","Electronics"],
        "Quantity": [2,10,5,1,3,8,6,2],
        "Price": [55000,700,1200,55000,15000,700,1200,55000]}
    df = pd.DataFrame(data)

df["Revenue"] = df["Quantity"] * df["Price"]

print(df.head())
print("\nShape:", df.shape)
print("\nData types:\n", df.dtypes)
print("\nSummary:\n", df.describe(include="all"))
print("\nMissing values:\n", df.isna().sum())
print("\nRevenue > 10000:\n", df[df["Revenue"] > 10000])
print("\nTop revenue records:\n", df.sort_values("Revenue", ascending=False).head())
df.to_csv("selected_retail_sales.csv", index=False)
print("\nSaved as selected_retail_sales.csv")
