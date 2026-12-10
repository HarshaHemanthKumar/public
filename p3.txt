# 3. EXPLORATORY DATA ANALYSIS USING VISUALIZATION
import warnings
# Suppress deprecation warnings from internal library calls to keep output clean
warnings.filterwarnings("ignore", category=DeprecationWarning)

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df=pd.DataFrame({
"Category":["Electronics","Electronics","Furniture","Furniture","Accessories",
            "Accessories","Electronics","Furniture","Accessories","Electronics"],
"Sales":[55000,62000,35000,42000,18000,22000,70000,39000,25000,68000],
"Quantity":[10,12,8,9,25,30,14,7,28,13],
"Profit":[8000,9500,5000,6200,3500,4100,11000,5200,4500,10000],

"Month":["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct"]})

plt.figure(figsize=(7,4))
plt.hist(df["Sales"],bins=5,edgecolor="black")
plt.title("Distribution of Sales")
plt.xlabel("Sales");
plt.ylabel("Frequency")
plt.show()

plt.figure(figsize=(7,4))
df.groupby("Category")["Sales"].sum().plot(kind="bar")
plt.title("Sales by Category")
plt.ylabel("Total Sales")
plt.show()

plt.figure(figsize=(7,4))
sns.boxplot(x=df["Profit"])
plt.title("Profit Distribution")
plt.show()

plt.figure(figsize=(8,4))
plt.plot(df["Month"],df["Sales"],marker="o")
plt.title("Monthly Sales Trend")
plt.xlabel("Month")
plt.ylabel("Sales")
plt.grid();
plt.show()

plt.figure(figsize=(7,4))
plt.scatter(df["Sales"],df["Profit"])
plt.title("Sales vs Profit")
plt.xlabel("Sales")
plt.ylabel("Profit")
plt.show()

plt.figure(figsize=(6,4))
sns.heatmap(df[["Sales","Quantity","Profit"]].corr(),annot=True)
plt.title("Correlation Heatmap")
plt.show()
