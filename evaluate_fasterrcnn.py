import json
import os

# Paths to your files
annotations_file = "E:/lung_tumor/annotations_test.json"
predictions_file = "E:/lung_tumor/predictions/predicted_bboxes.json"

# Load test annotations
with open(annotations_file) as f:
    test_annotations = json.load(f)

# Load predicted bboxes
with open(predictions_file) as f:
    predictions = json.load(f)

# IoU function
def compute_iou(box1, box2):
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    inter_area = max(0, x2 - x1) * max(0, y2 - y1)
    box1_area = (box1[2]-box1[0]) * (box1[3]-box1[1])
    box2_area = (box2[2]-box2[0]) * (box2[3]-box2[1])

    union_area = box1_area + box2_area - inter_area
    if union_area == 0:
        return 0
    return inter_area / union_area

# Evaluation thresholds
iou_threshold = 0.5

TP = 0
FP = 0
FN = 0

# Convert annotations and predictions to dict for faster lookup
ann_dict = {os.path.basename(a['image']): a['bboxes'] for a in test_annotations}
pred_dict = {os.path.basename(p['image']): p['bboxes'] for p in predictions}

total_gt_boxes = 0  # For overall accuracy

for img_name in ann_dict:
    gt_boxes = ann_dict[img_name]
    pred_boxes = pred_dict.get(img_name, [])

    total_gt_boxes += len(gt_boxes)
    matched = [False]*len(gt_boxes)

    # Check predictions
    for pb in pred_boxes:
        iou_max = 0
        match_idx = -1
        for i, gb in enumerate(gt_boxes):
            iou = compute_iou(pb, gb)
            if iou > iou_max:
                iou_max = iou
                match_idx = i
        if iou_max >= iou_threshold and not matched[match_idx]:
            TP += 1
            matched[match_idx] = True
        else:
            FP += 1

    # Count FN (ground truth boxes not detected)
    for m in matched:
        if not m:
            FN += 1

# Calculate metrics
precision = TP / (TP + FP) if (TP + FP) > 0 else 0
recall = TP / (TP + FN) if (TP + FN) > 0 else 0
f1_score = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
accuracy = TP / total_gt_boxes if total_gt_boxes > 0 else 0  # Overall accuracy

# Display results
print("===== Evaluation Results =====")
print(f"True Positives (TP): {TP}")
print(f"False Positives (FP): {FP}")
print(f"False Negatives (FN): {FN}")
print(f"Precision: {precision*100:.2f}%")
print(f"Recall: {recall*100:.2f}%")
print(f"F1 Score: {f1_score*100:.2f}%")
print(f"Overall Accuracy: {accuracy*100:.2f}%")
