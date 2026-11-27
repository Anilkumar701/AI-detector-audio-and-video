
import os
import shutil

# Location of the extracted CelebHQ-FM training images
SOURCE = r"C:\Users\deepi\Downloads\train"

# Destination folders in our project
BASE = os.path.dirname(os.path.abspath(__file__))

REAL_FOLDER = os.path.join(
    BASE, "dataset", "personal_photos", "real"
)

EDITED_FOLDER = os.path.join(
    BASE, "dataset", "personal_photos", "edited"
)

os.makedirs(REAL_FOLDER, exist_ok=True)
os.makedirs(EDITED_FOLDER, exist_ok=True)

real_count = 0
edited_count = 0
skipped_count = 0

for root, dirs, files in os.walk(SOURCE):
    for filename in files:

        if not filename.lower().endswith((".jpg", ".jpeg", ".png")):
            continue

        source_path = os.path.join(root, filename)
        name = os.path.splitext(filename)[0].lower()

        if name.endswith("_none"):
            destination = os.path.join(REAL_FOLDER, filename)
            real_count += 1

        elif name.endswith("_ref"):
            skipped_count += 1
            continue

        else:
            destination = os.path.join(EDITED_FOLDER, filename)
            edited_count += 1

        shutil.copy2(source_path, destination)

print("\nImage organization completed!")
print("Original images copied:", real_count)
print("Edited images copied:", edited_count)
print("Reference images skipped:", skipped_count)
print("\nExisting AI-generated images were not changed.")
