import os
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image

results = pd.read_csv("clustering_results.csv")

image_folder = "sample_images"
metrics = ["Euclidean_Group", "Manhattan_Group", "Cosine_Group"]

for metric in metrics:

    groups = sorted(results[metric].unique())
    columns = 5

    rows = len(groups)
    fig, axes = plt.subplots(
        rows, columns, figsize=(15, rows * 3)
    )

    if rows == 1:
        axes = [axes]

    for row, group in enumerate(groups):

        group_images = results[
            results[metric] == group
        ]["Image"].tolist()

        for col in range(columns):

            ax = axes[row][col]

            if col < len(group_images):
                filename = group_images[col]
                path = os.path.join(image_folder, filename)

                if os.path.exists(path):
                    image = Image.open(path)
                    ax.imshow(image)
                    ax.set_title(filename, fontsize=8)
                else:
                    ax.set_title("Image not found")

            ax.axis("off")

        axes[row][0].set_ylabel(
            "Group " + str(group),
            fontsize=12
        )

    fig.suptitle(metric.replace("_Group", "") + " Similarity Groups")
    plt.tight_layout()

    output_name = metric.replace("_Group", "").lower()
    plt.savefig("grouped_images_" + output_name + ".png")
    plt.close()

print("GROUPED IMAGE VISUALIZATION COMPLETED!")
print("Check the three generated PNG files.")