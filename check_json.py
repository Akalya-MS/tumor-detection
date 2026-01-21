import json
from pathlib import Path
from lung_tumor_dataset import LungTumorDataset
from torchvision import transforms as T

# Path to your JSON
json_path = r"E:\lung_tumor\annotations_bboxes.json"

# 1️⃣ Check JSON content
with open(json_path, "r") as f:
    data = json.load(f)

print(f"Total entries in JSON: {len(data)}")
print("First entry:", data[0])

# 2️⃣ Check if first image exists
first_image_path = Path(data[0]['image'])
print("Does first image exist?", first_image_path.exists())

# 3️⃣ Check dataset loading
transform = T.Compose([T.ToTensor()])
dataset = LungTumorDataset(json_path, transforms=transform)
print("Number of samples in dataset:", len(dataset))
