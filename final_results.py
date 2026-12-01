import pandas as pd
from sklearn.metrics import silhouette_score

# Load data
features = pd.read_csv("image_features.csv")
results = pd.read_csv("clustering_results.csv")

metrics = {
    "Euclidean": "euclidean_distance.csv",
    "Manhattan": "manhattan_distance.csv",
    "Cosine": "cosine_distance.csv"
}

summary = []

for metric, filename in metrics.items():

    distances = pd.read_csv(filename).values
    labels = results[metric + "_Group"]

    score = silhouette_score(
        distances,
        labels,
        metric="precomputed"
    )

    cluster_count = labels.nunique()

    summary.append({
        "Distance Metric": metric,
        "Silhouette Score": round(score, 4),
        "Number of Clusters": cluster_count,
        "Images Analysed": len(labels)
    })

# Create comparison table
df = pd.DataFrame(summary)

df = df.sort_values(
    by="Silhouette Score",
    ascending=False
)

df.to_csv("final_comparison.csv", index=False)

print("\nFINAL COMPARISON RESULTS")
print("------------------------")
print(df.to_string(index=False))

print("\nBEST PERFORMING METRIC:")
print(df.iloc[0]["Distance Metric"])