import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

data = {
    "CustomerID": range(1, 21),
    "AnnualIncome": [15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32,33,34],
    "SpendingScore": [39,81,6,77,40,76,6,94,3,72,60,54,66,29,98,45,50,88,73,35],
    "Age": [19,21,20,23,31,22,35,23,64,30,27,40,22,35,26,28,32,36,29,41]
}

df = pd.DataFrame(data)
X = df[["AnnualIncome","SpendingScore","Age"]]
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

kmeans = KMeans(n_clusters=3, random_state=42)
clusters = kmeans.fit_predict(X_pca)
df["Cluster"] = clusters

print("Cluster Centers (PCA space):\n", kmeans.cluster_centers_)
print("\nCluster Assignments:\n", df[["CustomerID","Cluster"]])

plt.figure(figsize=(6,4))
plt.scatter(X_pca[:,0], X_pca[:,1], c=clusters, cmap="viridis")
plt.title("Customer Clusters (PCA Reduced)")
plt.xlabel("PCA Component 1")
plt.ylabel("PCA Component 2")
plt.show()

plt.figure(figsize=(6,4))
df["Cluster"].value_counts().plot(kind="bar", color=["skyblue","salmon","lightgreen"])
plt.title("Cluster Counts")
plt.xlabel("Cluster")
plt.ylabel("Number of Customers")
plt.show()

plt.figure(figsize=(6,4))
plt.plot(df["CustomerID"], df["SpendingScore"], marker="o")
plt.title("Spending Score Trend")
plt.xlabel("CustomerID")
plt.ylabel("Spending Score")
plt.show()

plt.figure(figsize=(6,4))
sns.heatmap(df.groupby("Cluster")[["AnnualIncome","SpendingScore","Age"]].mean(), annot=True, cmap="Blues")
plt.title("Cluster Feature Means")
plt.show()
