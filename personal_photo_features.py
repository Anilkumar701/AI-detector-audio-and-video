
import cv2
import numpy as np
from skimage.feature import hog


def extract_personal_photo_features(image):

    # Convert PIL image to OpenCV-compatible RGB array
    image = image.convert("RGB")
    image_array = np.array(image)

    # Convert RGB image to grayscale
    gray = cv2.cvtColor(image_array, cv2.COLOR_RGB2GRAY)

    # Resize to fixed dimensions
    gray = cv2.resize(gray, (128, 128))

    features = []

    # 1. HOG features
    hog_features = hog(
        gray.astype(np.float32) / 255.0,
        orientations=9,
        pixels_per_cell=(16, 16),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        feature_vector=True
    )

    features.extend(hog_features)

    # 2. Local Binary Pattern-like texture features
    center = gray[1:-1, 1:-1]

    neighbors = [
        gray[:-2, :-2],
        gray[:-2, 1:-1],
        gray[:-2, 2:],
        gray[1:-1, 2:],
        gray[2:, 2:],
        gray[2:, 1:-1],
        gray[2:, :-2],
        gray[1:-1, :-2]
    ]

    lbp = np.zeros((126, 126), dtype=np.uint8)

    for index, neighbor in enumerate(neighbors):
        lbp |= (
            (neighbor >= center).astype(np.uint8) << index
        )

    lbp_hist, _ = np.histogram(
        lbp,
        bins=256,
        range=(0, 256),
        density=True
    )

    features.extend(lbp_hist)

    # 3. Image sharpness
    sharpness = cv2.Laplacian(
        gray,
        cv2.CV_64F
    ).var()

    features.append(float(sharpness))

    # 4. Brightness and contrast
    features.append(float(np.mean(gray)))
    features.append(float(np.std(gray)))

    return np.asarray(features, dtype=np.float32)
