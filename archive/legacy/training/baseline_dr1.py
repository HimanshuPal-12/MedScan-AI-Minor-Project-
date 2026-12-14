import os
import pandas as pd
from PIL import Image

import torch
import torch.nn as nn
import torch.optim as optim

from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models

# ================= PATH =================
CSV_PATH = r"C:\Minor Dataset\DR1\raw_data\train.csv"
IMG_DIR  = r"C:\Minor Dataset\DR1\raw_data\train_images"
SAVE_PATH = r"C:\Minor Dataset\Training\DenseNet121_baseline_DR1.pth"

# ================= CONFIG =================
IMG_SIZE = 224
BATCH_SIZE = 16
EPOCHS = 10
NUM_CLASSES = 5

# ================= DATASET =================
class APTOSDataset(Dataset):
    def __init__(self, csv_file, img_dir, transform=None):
        self.df = pd.read_csv(csv_file)
        self.img_dir = img_dir
        self.transform = transform

        # Remove rows with missing images
        valid_rows = []
        for i in range(len(self.df)):
            img_name = self.df.iloc[i]['id_code'] + ".png"
            img_path = os.path.join(self.img_dir, img_name)

            if os.path.exists(img_path):
                valid_rows.append(i)

        self.df = self.df.iloc[valid_rows].reset_index(drop=True)
        print(f"✅ Total valid images: {len(self.df)}")

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        img_name = self.df.iloc[idx]['id_code'] + ".png"
        label = int(self.df.iloc[idx]['diagnosis'])

        img_path = os.path.join(self.img_dir, img_name)

        image = Image.open(img_path).convert("RGB")

        if self.transform:
            image = self.transform(image)

        return image, label

# ================= TRANSFORM =================
transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor()
])

# ================= LOAD DATA =================
dataset = APTOSDataset(CSV_PATH, IMG_DIR, transform)

if len(dataset) == 0:
    raise ValueError("❌ Dataset is empty! Check paths.")

loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

print("✅ DataLoader ready")

# ================= MODEL FUNCTION =================
def get_baseline_model(num_classes):
    model = models.densenet121(weights=models.DenseNet121_Weights.DEFAULT)

    in_features = model.classifier.in_features
    model.classifier = nn.Linear(in_features, num_classes)

    return model

# ================= DEVICE =================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("✅ Using device:", device)

# ================= MODEL =================
model = get_baseline_model(NUM_CLASSES)
model.to(device)

# ================= TRAIN =================
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=1e-4)

print("🚀 Starting training...\n")

for epoch in range(EPOCHS):
    model.train()
    total_loss = 0

    for batch_idx, (images, labels) in enumerate(loader):
        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)
        loss = criterion(outputs, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

        # Debug print every few batches
        if batch_idx % 50 == 0:
            print(f"Epoch {epoch+1}, Batch {batch_idx}, Loss: {loss.item():.4f}")

    print(f"\n✅ Epoch {epoch+1}/{EPOCHS} completed, Total Loss: {total_loss:.4f}\n")

# ================= SAVE =================
torch.save(model.state_dict(), SAVE_PATH)
print(f" Model saved at: {SAVE_PATH}")