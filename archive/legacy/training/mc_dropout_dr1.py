import torch
import torch.nn as nn
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
import numpy as np
import os
import pandas as pd
import matplotlib.pyplot as plt

# ================= SETTINGS =================
IMG_SIZE = 224
BATCH_SIZE = 16
MC_PASSES = 20

DATASET_DIR = r"C:\Minor Dataset\DR1\processed_data"
MODEL_PATH  = r"C:\Minor Dataset\Training\DenseNet121_baseline_DR1.pth"

DISEASE = "DR"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ================= MODEL =================
class DenseNetMC(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.base = models.densenet121(weights=None)

        in_features = self.base.classifier.in_features

        self.base.classifier = nn.Sequential(
            nn.Dropout(p=0.5),
            nn.Linear(in_features, num_classes)
        )

    def forward(self, x):
        return self.base(x)


# ================= MAIN =================
def main():

    print("Running MC Dropout for:", DISEASE)
    print("Using device:", device)

    transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],
                             [0.229,0.224,0.225])
    ])

    test_dataset = datasets.ImageFolder(
        os.path.join(DATASET_DIR, "test"),
        transform=transform
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )

    NUM_CLASSES = len(test_dataset.classes)
    print("Classes:", test_dataset.classes)

    model = DenseNetMC(NUM_CLASSES)

    checkpoint = torch.load(MODEL_PATH, map_location=device)

    if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'], strict=False)
    else:
        model.load_state_dict(checkpoint, strict=False)

    model = model.to(device)

    # 🔥 enable dropout
    model.train()

    all_preds = []
    all_uncertainty = []
    all_labels = []

    with torch.no_grad():
        for images, labels in test_loader:

            images = images.to(device, non_blocking=True)
            labels = labels.to(device)

            mc_outputs = []

            for _ in range(MC_PASSES):
                outputs = model(images)
                probs = torch.softmax(outputs, dim=1)
                mc_outputs.append(probs.unsqueeze(0))

            mc_outputs = torch.cat(mc_outputs, dim=0)

            mean_probs = mc_outputs.mean(dim=0)
            variance = mc_outputs.var(dim=0).mean(dim=1)

            preds = torch.argmax(mean_probs, dim=1)

            all_preds.extend(preds.cpu().numpy())
            all_uncertainty.extend(variance.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    print("\nSample Predictions:", all_preds[:10])
    print("Sample Uncertainty:", all_uncertainty[:10])

    # ================= SAVE CSV =================
    df = pd.DataFrame({
        "Label": all_labels,
        "Prediction": all_preds,
        "Uncertainty": all_uncertainty
    })

    csv_path = f"C:\\Minor Dataset\\Training\\MC_results_{DISEASE}.csv"
    df.to_csv(csv_path, index=False)

    print("CSV saved at:", csv_path)

    # ================= COVERAGE VS ACCURACY =================
    thresholds = np.linspace(0, max(all_uncertainty), 20)

    coverage_list = []
    accuracy_list = []

    for t in thresholds:

        selected = [i for i, u in enumerate(all_uncertainty) if u <= t]

        if len(selected) == 0:
            continue

        correct = sum([
            1 for i in selected
            if all_preds[i] == all_labels[i]
        ])

        coverage = len(selected) / len(all_preds)
        accuracy = correct / len(selected)

        coverage_list.append(coverage)
        accuracy_list.append(accuracy)

    # ================= PLOT =================
    plt.figure()
    plt.plot(coverage_list, accuracy_list, marker='o')
    plt.xlabel("Coverage")
    plt.ylabel("Accuracy")
    plt.title(f"Coverage vs Accuracy ({DISEASE})")
    plt.grid()

    plot_path = f"C:\\Minor Dataset\\Training\\coverage_accuracy_{DISEASE}.png"
    plt.savefig(plot_path)

    print("Graph saved at:", plot_path)

    print("\nMC Dropout + Selective Prediction Completed ✅")


# ================= RUN =================
if __name__ == "__main__":
    main()