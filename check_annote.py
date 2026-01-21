import json

# Load the ground truth annotations
with open("annotations_bboxes.json") as f:
    gt_data = json.load(f)

print(f"Type of data: {type(gt_data)}")
print(f"Number of entries: {len(gt_data)}")

# Look at the first item
print("\nFirst item in the list:")
print(gt_data[0])

# Look at first 5 items (optional)
print("\nFirst 5 items:")
for item in gt_data[:5]:
    print(item)
