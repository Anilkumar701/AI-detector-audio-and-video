import os
import shutil
from huggingface_hub import snapshot_download

BASE = os.path.dirname(os.path.abspath(__file__))

# Dataset download location
SOURCE = os.path.join(BASE, "dataset", "face_dataset_download")

# Final folders
REAL = os.path.join(BASE, "dataset", "personal_photos", "real")
AI = os.path.join(BASE, "dataset", "personal_photos", "ai_generated")

os.makedirs(REAL, exist_ok=True)
os.makedirs(AI, exist_ok=True)

print("Downloading face dataset...")

snapshot_download(
    repo_id="shravya11/human-faces-dataset",
    repo_type="dataset",
    local_dir=SOURCE,
    allow_patterns=["real/**", "ai_generated/**"]
)

print("\nCopying images into project folders...")

count_real = 0
count_ai = 0

for category, destination in [
    ("real", REAL),
    ("ai_generated", AI)
]:
    source_folder = os.path.join(SOURCE, category)

    for root, dirs, files in os.walk(source_folder):
        for filename in files:
            if filename.lower().endswith((".jpg", ".jpeg", ".png")):
                source_path = os.path.join(root, filename)

                part_name = os.path.basename(root)
                new_name = f"{part_name}_{filename}"
                destination_path = os.path.join(destination, new_name)

                shutil.copy2(source_path, destination_path)

                if category == "real":
                    count_real += 1
                else:
                    count_ai += 1

print("\nDownload completed!")
print("Real face images:", count_real)
print("AI-generated face images:", count_ai)
print("Total images:", count_real + count_ai)