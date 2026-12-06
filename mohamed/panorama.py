
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import numpy as np

from shared.matcher import match_images, draw_matches


ROOT = Path(__file__).resolve().parent.parent

IMAGE_DIR = ROOT / "dataset" / "panorama"

OUTPUT_DIR = ROOT / "results" / "mohamed" / "panorama"

IMAGE_NAMES = [
    "panorama_1.jpeg",
    "panorama_2.jpeg",
    "panorama_3.jpeg",
    "panorama_4.jpeg",
    "panorama_5.jpeg"
]


def load_images():
    images = []

    for name in IMAGE_NAMES:
        path = IMAGE_DIR / name
        image = cv2.imread(str(path))

        if image is None:
            raise FileNotFoundError(path)

        images.append(image)

    return images


def estimate_homographies(images):
    homographies = []

    match_dir = OUTPUT_DIR / "matches"
    match_dir.mkdir(parents=True, exist_ok=True)

    for i in range(len(images) - 1):

        print(f"\nMatching image {i + 1} with {i + 2}")

        result = match_images(images[i], images[i + 1])

        print("Ratio matches:", result.num_ratio)
        print("RANSAC inliers:", result.num_good)

        if result.homography is None:
            raise RuntimeError(
                f"Homography failed for images {i + 1} and {i + 2}"
            )

        match_path = match_dir / f"{i + 1}_{i + 2}.jpg"

        draw_matches(
            images[i],
            images[i + 1],
            result,
            match_path
        )

        # Maps image i to image i+1
        homographies.append(result.homography)

    return homographies


def calculate_transforms(homographies, count):
    center = count // 2

    transforms = [None] * count

    # Image 3 is the reference image
    transforms[center] = np.eye(3)

    # Transform images to the left of image 3
    for i in range(center - 1, -1, -1):
        transforms[i] = transforms[i + 1] @ homographies[i]

    # Transform images to the right of image 3
    for i in range(center + 1, count):
        transforms[i] = (
            transforms[i - 1] @ np.linalg.inv(homographies[i - 1])
        )

    return transforms


def calculate_canvas(images, transforms):
    corners = []

    for image, H in zip(images, transforms):

        h, w = image.shape[:2]

        points = np.float32([
            [0, 0],
            [w, 0],
            [w, h],
            [0, h]
        ]).reshape(-1, 1, 2)

        transformed = cv2.perspectiveTransform(points, H)

        corners.append(transformed.reshape(-1, 2))

    corners = np.concatenate(corners)

    min_x, min_y = np.floor(corners.min(axis=0)).astype(int)
    max_x, max_y = np.ceil(corners.max(axis=0)).astype(int)

    width = max_x - min_x
    height = max_y - min_y

    if width <= 0 or height <= 0 or width * height > 150_000_000:
        print("Min bounds:", min_x, min_y)
        print("Max bounds:", max_x, max_y)
        print("Width:", width)
        print("Height:", height)
        raise RuntimeError("Invalid panorama dimensions.")

    translation = np.array([
        [1, 0, -min_x],
        [0, 1, -min_y],
        [0, 0, 1]
    ], dtype=np.float64)

    return translation, width, height


def stitch_images(images, transforms):

    translation, width, height = calculate_canvas(
        images, transforms
    )

    result = np.zeros((height, width, 3), np.float32)
    weights = np.zeros((height, width), np.float32)

    warped_masks = []

    for image, H in zip(images, transforms):

        final_H = translation @ H

        h, w = image.shape[:2]

        mask = np.ones((h, w), np.uint8) * 255

        warped = cv2.warpPerspective(
            image,
            final_H,
            (width, height)
        )

        warped_mask = cv2.warpPerspective(
            mask,
            final_H,
            (width, height)
        )

        warped_masks.append(warped_mask)

        distance = cv2.distanceTransform(
            warped_mask,
            cv2.DIST_L2,
            3
        )

        weight = distance + 1.0
        weight[warped_mask == 0] = 0

        result += warped.astype(np.float32) * weight[:, :, None]
        weights += weight

    panorama = result / np.maximum(weights[:, :, None], 1e-6)

    panorama = np.clip(panorama, 0, 255).astype(np.uint8)

    valid = (weights > 0).astype(np.uint8)

    x, y, w, h = cv2.boundingRect(valid)

    panorama = panorama[y:y+h, x:x+w]

    # Draw source image boundaries for seam inspection
    seam_check = panorama.copy()

    colors = [
        (0, 0, 255),
        (0, 255, 0),
        (255, 0, 0),
        (0, 255, 255),
        (255, 0, 255)
    ]

    for mask, color in zip(warped_masks, colors):

        cropped_mask = mask[y:y+h, x:x+w]

        contours, _ = cv2.findContours(
            cropped_mask,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        cv2.drawContours(
            seam_check,
            contours,
            -1,
            color,
            2
        )

    return panorama, seam_check


def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    images = load_images()

    print("Loaded", len(images), "images")

    homographies = estimate_homographies(images)
    for i, H in enumerate(homographies):
        print(f"\nHomography {i + 1} ({i + 1} -> {i + 2}):")
        print(H)

        if H is not None:
            print("Determinant:", np.linalg.det(H))

    transforms = calculate_transforms(
        homographies,
        len(images)
    )

    panorama, seam_check = stitch_images(
        images,
        transforms
    )

    cv2.imwrite(
        str(OUTPUT_DIR / "panorama.jpg"),
        panorama
    )

    cv2.imwrite(
        str(OUTPUT_DIR / "seam_check.png"),
        seam_check
    )

    print("\nPanorama completed!")
    print("Saved to:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
