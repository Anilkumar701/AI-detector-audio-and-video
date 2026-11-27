
import os
from PIL import Image
from personal_photo_detector import predict_personal_photo

BASE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(BASE, "dataset", "personal_photos")

for category in ["real", "edited", "ai_generated"]:

    folder = os.path.join(DATA, category)

    print("\n" + "=" * 45)
    print("ACTUAL CATEGORY:", category.upper())
    print("=" * 45)

    files = [
        f for f in os.listdir(folder)
        if f.lower().endswith((".jpg", ".jpeg", ".png", ".webp"))
    ]

    for filename in sorted(files)[:10]:

        path = os.path.join(folder, filename)

        try:
            with Image.open(path) as image:
                result = predict_personal_photo(image)

            print("\nImage:", filename)
            print("Predicted:", result["predicted_label"])
            print("Scores:")

            for label, score in result["confidence_scores"].items():
                print(f"{label}: {score}%")

        except Exception as e:
            print("Skipped:", filename, "-", e)

