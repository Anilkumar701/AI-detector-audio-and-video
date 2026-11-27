import os
import io
import pandas as pd
from PIL import Image

# Read the downloaded dataset
df = pd.read_parquet("ALB.parquet")

# Create output folders
real_folder = "dataset/identity_documents/real"
edited_folder = "dataset/identity_documents/edited"

os.makedirs(real_folder, exist_ok=True)
os.makedirs(edited_folder, exist_ok=True)

real_count = 0
edited_count = 0

for index, row in df.iterrows():
    image_data = row["image"]["bytes"]
    img = Image.open(io.BytesIO(image_data)).convert("RGB")
    category = row["category"]

    if category == "positive":
        output_folder = real_folder
        real_count += 1

    elif category in [
        "fraud_inpaint_and_rewrite",
        "fraud_crop_and_replace"
    ]:
        output_folder = edited_folder
        edited_count += 1

    else:
        print("Skipped unknown category:", category)
        continue

    filename = f"idspace_{index + 1:03d}.jpg"
    output_path = os.path.join(output_folder, filename)
    img.save(output_path, "JPEG")

print("\nImage extraction completed!")
print("Original documents:", real_count)
print("Manipulated documents:", edited_count)
print("Total extracted:", real_count + edited_count)