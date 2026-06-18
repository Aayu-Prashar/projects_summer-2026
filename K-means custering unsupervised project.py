import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_wine
from sklearn.cluster import KMeans
from sklearn.metrics import confusion_matrix

wine = load_wine()
X = wine.data
y = wine.target
df = pd.DataFrame(X, columns=wine.feature_names)
df['target'] = y

kmeans = KMeans(n_clusters=3, random_state=42)
df['cluster'] = kmeans.fit_predict(X)

print("\nCluster Counts:\n", df['cluster'].value_counts())
cm = confusion_matrix(y, df['cluster'])
print("\nConfusion Matrix:\n", cm)

plt.figure(figsize=(6,4))
plt.plot(df.index, df['alcohol'])
plt.title("Line Plot of Alcohol Content")
plt.xlabel("Index")
plt.ylabel("Alcohol")
plt.show()

plt.figure(figsize=(6,4))
df['cluster'].value_counts().plot(kind='bar', color=['skyblue','salmon','lightgreen'])
plt.title("Bar Plot of Cluster Counts")
plt.xlabel("Cluster")
plt.ylabel("Count")
plt.show()

plt.figure(figsize=(6,4))
plt.scatter(df['alcohol'], df['malic_acid'], c=df['cluster'], cmap='viridis')
plt.title("Scatter Plot of Clusters")
plt.xlabel("Alcohol")
plt.ylabel("Malic Acid")
plt.show()

plt.figure(figsize=(6,4))
sns.heatmap(cm, annot=True, cmap="Blues", xticklabels=np.unique(df['cluster']), yticklabels=wine.target_names)
plt.title("Confusion Matrix Heatmap")
plt.xlabel("Predicted Cluster")
plt.ylabel("True Class")
plt.show()
