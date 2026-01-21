import os
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

# Custom Dataset for Lung Tumor Segmentation
class LungTumorDataset(Dataset):
    def __init__(self, image_dir, mask_dir, transform=None):
        self.image_dir = image_dir
        self.mask_dir = mask_dir
        self.transform = transform

        # List all image files
        self.image_files = sorted([f for f in os.listdir(image_dir) if f.endswith((".png", ".jpg", ".jpeg"))])
        self.mask_files = sorted([f for f in os.listdir(mask_dir) if f.endswith((".png", ".jpg", ".jpeg"))])

        if len(self.image_files) == 0 or len(self.mask_files) == 0:
            raise ValueError("No images or masks found! Check your paths.")

        if len(self.image_files) != len(self.mask_files):
            raise ValueError("Number of images and masks do not match!")

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        # Load image and mask
        img_path = os.path.join(self.image_dir, self.image_files[idx])
        mask_path = os.path.join(self.mask_dir, self.mask_files[idx])

        image = Image.open(img_path).convert("RGB")
        mask = Image.open(mask_path).convert("L")  # single-channel mask

        if self.transform:
            image = self.transform(image)
            mask = self.transform(mask)

        return image, mask


# Transformations
transform = transforms.Compose([
    transforms.Resize((256, 256)),  # resize both image and mask
    transforms.ToTensor(),
])

# Paths
train_image_dir = r"E:\lung_tumor\new_data\train\image"
train_mask_dir = r"E:\lung_tumor\new_data\train\mask"

# Create Dataset
train_dataset = LungTumorDataset(train_image_dir, train_mask_dir, transform=transform)
print("Number of training samples:", len(train_dataset))

# DataLoader
train_loader = DataLoader(train_dataset, batch_size=2, shuffle=True)

# Test one batch
for images, masks in train_loader:
    print("Images batch shape:", images.shape)
    print("Masks batch shape:", masks.shape)
    break
