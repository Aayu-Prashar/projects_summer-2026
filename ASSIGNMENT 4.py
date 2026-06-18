import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import AgglomerativeClustering

np.random.seed(42)

occasional = np.random.multivariate_normal([2, 150], [[0.5, 10], [10, 800]], 10)
regular = np.random.multivariate_normal([7, 600], [[1, 30], [30, 2000]], 10)
premium = np.random.multivariate_normal([15, 1800], [[2, 50], [50, 5000]], 10)

data = np.vstack([occasional, regular, premium])
data = np.clip(data, a_min=[1, 20], a_max=[30, 5000])

df = pd.DataFrame(data, columns=['Number of Orders', 'Total Spending Amount'])
df.index = [f'CUST_{i+1:03d}' for i in range(30)]
df.index.name = 'Customer ID'

df['Number of Orders'] = df['Number of Orders'].round().astype(int)
df['Total Spending Amount'] = df['Total Spending Amount'].round(2)

scaler = StandardScaler()
scaled_features = scaler.fit_transform(df)

hc = AgglomerativeClustering(n_clusters=3, metric='euclidean', linkage='ward')
df['Cluster_Label'] = hc.fit_predict(scaled_features)

cluster_means = df.groupby('Cluster_Label')['Total Spending Amount'].mean().sort_values()

persona_mapping = {
    cluster_means.index[0]: 'Occasional Customers',
    cluster_means.index[1]: 'Regular Customers',
    cluster_means.index[2]: 'Premium Customers'
}

df['Customer Segment'] = df['Cluster_Label'].map(persona_mapping)

print("=== Customer Segmentation Results ===")
print(df[['Number of Orders', 'Total Spending Amount', 'Customer Segment']].to_string())

print("\n=== Segment Summary Profiles ===")
summary = df.groupby('Customer Segment').agg({
    'Number of Orders': 'mean',
    'Total Spending Amount': 'mean',
    'Cluster_Label': 'count'
}).rename(columns={'Cluster_Label': 'Customer Count'})
print(summary)

plt.figure(figsize=(10, 6))

colors = {
    'Occasional Customers': '#ff7f0e',
    'Regular Customers': '#1f77b4',
    'Premium Customers': '#2ca02c'
}

for segment, color in colors.items():
    sub_df = df[df['Customer Segment'] == segment]
    plt.scatter(sub_df['Number of Orders'], sub_df['Total Spending Amount'], 
                s=100, c=color, label=segment, edgecolors='black', alpha=0.8)

plt.title('Customer Segmentation using Hierarchical Clustering', fontsize=14, fontweight='bold')
plt.xlabel('Number of Orders', fontsize=12)
plt.ylabel('Total Spending Amount ($)', fontsize=12)
plt.grid(True, linestyle='--', alpha=0.5)
plt.legend(title="Customer Tiers", fontsize=11)
plt.tight_layout()

plt.show()