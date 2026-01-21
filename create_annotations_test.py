import os
import json
import cv2
import numpy as np

# Paths
test_image_folder = "E:/lung_tumor/new_data/test/image"
test_mask_folder = "E:/lung_tumor/new_data/test/mask"

annotations = []

# Loop over each test image
for mask_name in os.listdir(test_mask_folder):
    mask_path = os.path.join(test_mask_folder, mask_name)
    image_name = mask_name.replace(".png", ".jpg")  # adjust if image extensions differ
    image_path = os.path.join(test_image_folder, image_name)

    if not os.path.exists(image_path):
        continue  # skip if image does not exist

    # Load mask
    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    if mask is None:
        continue

    # Threshold mask to binary
    _, thresh = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)

    # Find contours
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    bboxes = []
    labels = []

    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        bboxes.append([int(x), int(y), int(x + w), int(y + h)])
        labels.append(1)  # tumor = 1

    annotations.append({
        "image": image_path,
        "bboxes": bboxes,
        "labels": labels
    })

# Save to JSON
with open("annotations_test.json", "w") as f:
    json.dump(annotations, f, indent=4)

print(f"Test annotations saved to 'annotations_test.json'. Number of test images: {len(annotations)}")
