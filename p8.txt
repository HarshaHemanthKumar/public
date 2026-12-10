import warnings
# Suppress deprecation warnings from internal library calls to keep output clean
warnings.filterwarnings("ignore", category=DeprecationWarning)

#8. K-MEANS CLUSTERING FOR CUSTOMER SEGMENTATION
#Aim: Segment customers into meaningful groups using K-Means clustering.
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

data = {
    "Income": [20, 22, 25, 27, 30, 70, 72, 75, 78, 80],
    "SpendingScore": [80, 85, 78, 82, 75, 20, 25, 18, 22, 15]
}

df = pd.DataFrame(data)

X = df[["Income", "SpendingScore"]]

# K-Means
model = KMeans(n_clusters=3, random_state=42, n_init=10)

df["Cluster"] = model.fit_predict(X)

print(df)

# Cluster centers
print("\nCluster Centers:")
print(model.cluster_centers_)

# Visualization
plt.scatter(df["Income"], df["SpendingScore"], c=df["Cluster"])
plt.xlabel("Annual Income")
plt.ylabel("Spending Score")
plt.title("Customer Segmentation using K-Means")
plt.show()
