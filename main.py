import os
import numpy as np
import pandas as pd

from PIL import Image
from skimage.feature import graycomatrix, graycoprops

# Image folder
image_folder = "sample_images"

features = []

# Read images
for filename in os.listdir(image_folder):

    if filename.lower().endswith((".jpg", ".jpeg", ".png")):

        path = os.path.join(image_folder, filename)

        # Open and resize image
        image = Image.open(path).convert("L").resize((128, 128))

        image = np.array(image)

        # Calculate brightness and contrast
        brightness = np.mean(image)
        contrast = np.std(image)

        # Convert image to 16 gray levels
        gray = (image // 16).astype(np.uint8)

        # Extract texture using GLCM
        glcm = graycomatrix(
            gray,
            distances=[1],
            angles=[0],
            levels=16,
            symmetric=True,
            normed=True
        )

        texture_contrast = graycoprops(glcm, "contrast")[0, 0]
        homogeneity = graycoprops(glcm, "homogeneity")[0, 0]
        energy = graycoprops(glcm, "energy")[0, 0]

        features.append([
            filename,
            brightness,
            contrast,
            texture_contrast,
            homogeneity,
            energy
        ])

# Create table
df = pd.DataFrame(
    features,
    columns=[
        "Image",
        "Brightness",
        "Contrast",
        "Texture_Contrast",
        "Homogeneity",
        "Energy"
    ]
)

# Save extracted features
df.to_csv("image_features.csv", index=False)

print("IMAGE FEATURE EXTRACTION COMPLETED!")
print("Total images analysed:", len(df))
print(df.head())

print("\nFeatures saved in image_features.csv")