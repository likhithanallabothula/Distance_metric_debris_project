import pandas as pd

from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import silhouette_score

# Load distance matrices
euclidean = pd.read_csv("euclidean_distance.csv").values
manhattan = pd.read_csv("manhattan_distance.csv").values
cosine = pd.read_csv("cosine_distance.csv").values

# Load image names
df = pd.read_csv("image_features.csv")

# Store results
results = {}

# Perform clustering
distances = {
    "Euclidean": euclidean,
    "Manhattan": manhattan,
    "Cosine": cosine
}

for name, matrix in distances.items():

    model = AgglomerativeClustering(
        n_clusters=3,
        metric="precomputed",
        linkage="average"
    )

    labels = model.fit_predict(matrix)

    score = silhouette_score(
        matrix,
        labels,
        metric="precomputed"
    )

    results[name] = {
        "Labels": labels,
        "Silhouette Score": score
    }

    print("\n", name)
    print("Silhouette Score:", round(score, 4))

# Save clustering results
output = pd.DataFrame({
    "Image": df["Image"],
    "Euclidean_Group": results["Euclidean"]["Labels"],
    "Manhattan_Group": results["Manhattan"]["Labels"],
    "Cosine_Group": results["Cosine"]["Labels"]
})

output.to_csv("clustering_results.csv", index=False)

print("\nCLUSTERING COMPLETED!")
print("Results saved in clustering_results.csv")