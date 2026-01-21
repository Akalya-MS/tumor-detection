import os
import json

json_path = r"E:\lung_tumor\predictions\predicted_bboxes.json"

# Check if file exists
if os.path.exists(json_path):
    print(f"File exists: {json_path}")
    
    # Load JSON
    with open(json_path, "r") as f:
        data = json.load(f)
    
    print(f"Type of data: {type(data)}")
    print(f"Number of entries: {len(data)}\n")
    
    # Print first item as sample
    if len(data) > 0:
        print("First item in the list:")
        print(data[0])
else:
    print(f"File NOT found: {json_path}")
