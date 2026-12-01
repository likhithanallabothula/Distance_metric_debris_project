import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import silhouette_score

# Load distance matrices
euclidean = pd.read_csv("euclidean_distance.csv").values
manhattan = pd.read_csv("manhattan_distance.csv").values
cosine = pd.read_csv("cosine_distance.csv").values

# Load clustering results
df = pd.read_csv("clustering_results.csv")

# Calculate silhouette scores
scores = {
    "Euclidean": silhouette_score(
        euclidean, df["Euclidean_Group"], metric="precomputed"
    ),
    "Manhattan": silhouette_score(
        manhattan, df["Manhattan_Group"], metric="precomputed"
    ),
    "Cosine": silhouette_score(
        cosine, df["Cosine_Group"], metric="precomputed"
    )
}

# Graph 1: Silhouette score comparison
plt.figure(figsize=(8, 5))
plt.bar(scores.keys(), scores.values())
plt.title("Distance Metric Comparison")
plt.xlabel("Distance Metrics")
plt.ylabel("Silhouette Score")
plt.ylim(-1, 1)
plt.savefig("silhouette_comparison.png")
plt.show()

# Graph 2: Cluster distribution
cluster_counts = pd.DataFrame({
    "Euclidean": df["Euclidean_Group"].value_counts().sort_index(),
    "Manhattan": df["Manhattan_Group"].value_counts().sort_index(),
    "Cosine": df["Cosine_Group"].value_counts().sort_index()
}).fillna(0)

cluster_counts.plot(kind="bar", figsize=(9, 5))
plt.title("Image Distribution Across Clusters")
plt.xlabel("Cluster Number")
plt.ylabel("Number of Images")
plt.tight_layout()
plt.savefig("cluster_distribution.png")
plt.show()

# Graphs 3: Distance heatmaps
matrices = {
    "Euclidean": euclidean,
    "Manhattan": manhattan,
    "Cosine": cosine
}

for name, matrix in matrices.items():
    plt.figure(figsize=(7, 5))
    sns.heatmap(matrix, cmap="viridis")
    plt.title(name + " Distance Heatmap")
    plt.xlabel("Images")
    plt.ylabel("Images")
    plt.tight_layout()
    plt.savefig(name.lower() + "_heatmap.png")
    plt.show()

print("ALL GRAPHS GENERATED SUCCESSFULLY!")
print("Silhouette scores:", scores)