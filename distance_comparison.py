import pandas as pd
import numpy as np

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import pairwise_distances

# Load extracted image features
df = pd.read_csv("image_features.csv")

# Select numerical features
X = df.drop(columns=["Image"])

# Normalize features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Calculate distance matrices
euclidean = pairwise_distances(X_scaled, metric="euclidean")
manhattan = pairwise_distances(X_scaled, metric="manhattan")
cosine = pairwise_distances(X_scaled, metric="cosine")

# Save distance matrices
pd.DataFrame(euclidean).to_csv("euclidean_distance.csv", index=False)
pd.DataFrame(manhattan).to_csv("manhattan_distance.csv", index=False)
pd.DataFrame(cosine).to_csv("cosine_distance.csv", index=False)

print("DISTANCE CALCULATION COMPLETED!")
print("Euclidean Distance:", euclidean.shape)
print("Manhattan Distance:", manhattan.shape)
print("Cosine Distance:", cosine.shape)