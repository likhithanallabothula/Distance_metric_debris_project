import time
import pandas as pd

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import pairwise_distances
from sklearn.cluster import AgglomerativeClustering

df = pd.read_csv("image_features.csv")

X = df.drop(columns=["Image"])
X = StandardScaler().fit_transform(X)

metrics = ["euclidean", "manhattan", "cosine"]

results = []

for metric in metrics:

    start = time.perf_counter()

    distance_matrix = pairwise_distances(
        X, metric=metric
    )

    distance_time = time.perf_counter() - start

    start = time.perf_counter()

    model = AgglomerativeClustering(
        n_clusters=3,
        metric="precomputed",
        linkage="average"
    )

    labels = model.fit_predict(distance_matrix)

    clustering_time = time.perf_counter() - start

    results.append({
        "Distance Metric": metric.capitalize(),
        "Distance Calculation Time (seconds)": round(distance_time, 6),
        "Clustering Time (seconds)": round(clustering_time, 6),
        "Total Time (seconds)": round(
            distance_time + clustering_time, 6
        )
    })

output = pd.DataFrame(results)

output.to_csv("performance_comparison.csv", index=False)

print("\nEXECUTION TIME COMPARISON")
print("-------------------------")
print(output.to_string(index=False))

print("\nResults saved in performance_comparison.csv")