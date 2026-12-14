import os
from PIL import Image

import torch
import torch.nn as nn
import torch.optim as optim

from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models

# ================= PATH =================
DATASET_DIR = r"C:\Minor Dataset\BC1\processed_data"
SAVE_PATH = r"C:\Minor Dataset\Training\DenseNet121_baseline_BC1.pth"

# ================= CONFIG =================
IMG_SIZE = 224
BATCH_SIZE = 16
EPOCHS = 10
NUM_CLASSES = 2

# ================= DATASET =================
class BCDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        self.image_paths = []
        self.labels = []
        self.transform = transform

        for root, dirs, files in os.walk(root_dir):
            for file in files:
                if file.endswith(".png"):
                    path = os.path.join(root, file)

                    if "class0" in file:
                        label = 0
                    else:
                        label = 1

                    self.image_paths.append(path)
                    self.labels.append(label)

        print(f"✅ Total images loaded: {len(self.image_paths)}")

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        image = Image.open(self.image_paths[idx]).convert("RGB")

        if self.transform:
            image = self.transform(image)

        return image, self.labels[idx]

# ================= TRANSFORM =================
transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor()
])

# ================= LOAD DATA =================
dataset = BCDataset(DATASET_DIR, transform)

if len(dataset) == 0:
    raise ValueError("❌ Dataset is empty! Check path.")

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

        if batch_idx % 50 == 0:
            print(f"Epoch {epoch+1}, Batch {batch_idx}, Loss: {loss.item():.4f}")

    print(f"\n✅ Epoch {epoch+1}/{EPOCHS}, Total Loss: {total_loss:.4f}\n")

# ================= SAVE =================
torch.save(model.state_dict(), SAVE_PATH)
print(f"💾 Model saved at: {SAVE_PATH}")