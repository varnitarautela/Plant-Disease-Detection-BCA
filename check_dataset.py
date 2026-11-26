import os

dataset_path = "dataset/PlantVillage"

for folder in os.listdir(dataset_path):

    path = os.path.join(dataset_path, folder)

    if os.path.isdir(path):

        images = [
            f for f in os.listdir(path)
            if f.lower().endswith(
                (".jpg", ".jpeg", ".png")
            )
        ]

        print(folder, ":", len(images))