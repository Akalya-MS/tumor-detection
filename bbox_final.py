import os
import cv2
import numpy as np
from tensorflow.keras.models import load_model

# ======================
# PATHS
# ======================
unet_model_path = r"E:\lung_tumor\unet_keras_best_weights.h5"
test_image_path = r"E:\lung_tumor\new_data\test\image\lung_074_slice299.jpg"
output_path = r"E:\lung_tumor\pipeline_predictions\lung_074_final_output.jpg"

# ======================
# LOAD U-NET
# ======================
print("Loading U-Net model...")
unet = load_model(unet_model_path, compile=False)
print("✅ U-Net loaded successfully!")

# ======================
# LOAD IMAGE
# ======================
image = cv2.imread(test_image_path)
if image is None:
    raise FileNotFoundError(f"Cannot read image: {test_image_path}")

orig_h, orig_w = image.shape[:2]

# ======================
# U-NET MASK PREDICTION
# ======================
image_resized = cv2.resize(image, (256, 256))
input_image = np.expand_dims(image_resized / 255.0, axis=0)
mask_pred = unet.predict(input_image, verbose=0)[0]
mask_pred = (mask_pred > 0.5).astype(np.uint8)  # binary mask
mask_pred = cv2.resize(mask_pred, (orig_w, orig_h))  # resize to original size

# ======================
# MASK → BOUNDING BOX
# ======================
coords = np.column_stack(np.where(mask_pred > 0))
if len(coords) == 0:
    raise ValueError("No tumor detected in mask!")

x, y, w, h = cv2.boundingRect(coords)
x1, y1, x2, y2 = x, y, x + w, y + h

# ======================
# DRAW BOX ON ORIGINAL IMAGE
# ======================
output_image = image.copy()
cv2.rectangle(output_image, (x1, y1), (x2, y2), (0, 255, 0), 2)
cv2.putText(output_image, "Tumor", (x1, y1-10),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

# ======================
# SAVE OUTPUT
# ======================
os.makedirs(os.path.dirname(output_path), exist_ok=True)
cv2.imwrite(output_path, output_image)
print(f"✅ Pipeline output saved: {output_path}")

# ======================
# SHOW OUTPUT IMAGE
# ======================
cv2.imshow("Pipeline Output - Tumor BBox", output_image)
cv2.waitKey(0)
cv2.destroyAllWindows()
