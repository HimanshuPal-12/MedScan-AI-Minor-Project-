import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
import os


def main():

    # ================= PATH =================
    DATASET_DIR = r"C:\Minor Dataset\CX1\processed_data"
    SAVE_PATH = r"C:\Minor Dataset\Training\DenseNet121_baseline_CX.pth"

    train_dir = os.path.join(DATASET_DIR, "train")
    val_dir   = os.path.join(DATASET_DIR, "val")
    test_dir  = os.path.join(DATASET_DIR, "test")

    # ================= SETTINGS =================
    BATCH_SIZE = 64   # increase if GPU allows
    EPOCHS = 10       # recommended baseline
    LR = 1e-4
    IMG_SIZE = 224

    # ================= DEVICE =================
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    torch.backends.cudnn.benchmark = True

    # ================= TRANSFORMS =================
    train_transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ToTensor(),
        transforms.Normalize(
            [0.485,0.456,0.406],
            [0.229,0.224,0.225]
        )
    ])

    val_transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(
            [0.485,0.456,0.406],
            [0.229,0.224,0.225]
        )
    ])

    # ================= DATASETS =================
    train_dataset = datasets.ImageFolder(train_dir, transform=train_transform)
    val_dataset   = datasets.ImageFolder(val_dir, transform=val_transform)
    test_dataset  = datasets.ImageFolder(test_dir, transform=val_transform)

    print("Classes:", train_dataset.classes)

    # ================= DATALOADERS =================
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE,
                              shuffle=True, num_workers=0, pin_memory=True)

    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE,
                            num_workers=0, pin_memory=True)

    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE,
                             num_workers=0, pin_memory=True)

    # ================= MODEL =================
    model = models.densenet121(weights="DEFAULT")

    # Train full model (better for large dataset)
    for param in model.parameters():
        param.requires_grad = True

    in_features = model.classifier.in_features
    model.classifier = nn.Linear(in_features, len(train_dataset.classes))

    model = model.to(device)

    # ================= LOSS & OPTIMIZER =================
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LR)

    # ================= TRAINING =================
    for epoch in range(EPOCHS):

        model.train()
        correct = 0
        total = 0

        for images, labels in train_loader:

            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            optimizer.zero_grad()

            outputs = model(images)
            loss = criterion(outputs, labels)

            loss.backward()
            optimizer.step()

            _, pred = torch.max(outputs, 1)

            total += labels.size(0)
            correct += (pred == labels).sum().item()

        train_acc = 100 * correct / total
        print(f"Epoch {epoch+1}/{EPOCHS} | Train Acc: {train_acc:.2f}%")

        # ================= VALIDATION =================
        model.eval()
        correct = 0
        total = 0

        with torch.no_grad():
            for images, labels in val_loader:

                images = images.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)

                outputs = model(images)
                _, pred = torch.max(outputs, 1)

                total += labels.size(0)
                correct += (pred == labels).sum().item()

        val_acc = 100 * correct / total
        print(f"Validation Acc: {val_acc:.2f}%\n")

    # ================= TEST =================
    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in test_loader:

            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            outputs = model(images)
            _, pred = torch.max(outputs, 1)

            total += labels.size(0)
            correct += (pred == labels).sum().item()

    test_acc = 100 * correct / total
    print("Test Accuracy:", test_acc)

    # ================= SAVE MODEL =================
    print("Saving baseline model...")

    os.makedirs(os.path.dirname(SAVE_PATH), exist_ok=True)

    torch.save(model.state_dict(), SAVE_PATH)

    print(" Model saved at:", SAVE_PATH)


if __name__ == "__main__":
    main()