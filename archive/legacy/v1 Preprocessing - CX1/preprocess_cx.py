import os
import pandas as pd
from PIL import Image
from torchvision import transforms
from tqdm import tqdm
import random
import uuid

# ================= PATHS =================
ROOT_DIR = r"C:\Minor Dataset\Chest X-Ray"
OUT_DIR  = r"C:\Minor Dataset\CX1\processed_data"

TRAIN_CSV = os.path.join(ROOT_DIR, "train.csv")
VALID_CSV = os.path.join(ROOT_DIR, "valid.csv")

IMG_SIZE = 224

print("Preprocessing started...")

# ================= TARGET CLASSES =================
TARGET_CLASSES = {
    'Pneumonia': 'Pneumonia',
    'Pleural Effusion': 'Pleural_Effusion',
    'Pneumothorax': 'Pneumothorax',
    'No Finding': 'No_Finding'
}

# ================= TRANSFORM (NO GPU) =================
transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE))
])

# ================= LOAD CSV =================
def collect_samples(csv_path):

    df = pd.read_csv(csv_path)
    samples = []

    for _, row in df.iterrows():

        positives = []

        for c in TARGET_CLASSES:
            if row[c] == 1 or row[c] == -1:
                positives.append(c)

        # Keep only SINGLE label images
        if len(positives) == 1:

            label = TARGET_CLASSES[positives[0]]

            clean_path = row['Path'].replace("CheXpert-v1.0-small/", "")
            img_path = os.path.join(ROOT_DIR, clean_path.replace("/", os.sep))

            patient_id = clean_path.split("/")[1]

            if os.path.exists(img_path):
                samples.append((img_path, label, patient_id))

    return samples


# ================= LOAD DATA =================
train_samples = collect_samples(TRAIN_CSV)
valid_samples = collect_samples(VALID_CSV)

print("Train samples:", len(train_samples))
print("Valid samples:", len(valid_samples))

# ================= PATIENT-WISE SPLIT =================
patients = {}

for img, label, pid in train_samples:
    if pid not in patients:
        patients[pid] = []
    patients[pid].append((img, label))

patient_ids = list(patients.keys())
random.shuffle(patient_ids)

train_cut = int(0.8 * len(patient_ids))
val_cut   = int(0.9 * len(patient_ids))

train_patients = patient_ids[:train_cut]
val_patients   = patient_ids[train_cut:val_cut]
test_patients  = patient_ids[val_cut:]

train_data, val_data, test_data = [], [], []

for pid in train_patients:
    train_data.extend(patients[pid])

for pid in val_patients:
    val_data.extend(patients[pid])

for pid in test_patients:
    test_data.extend(patients[pid])

print("Train:", len(train_data))
print("Val:", len(val_data))
print("Test:", len(test_data))

# ================= PROCESS FUNCTION =================
def process(data, split):

    for src, label in tqdm(data, desc=f"Processing {split}"):

        out_dir = os.path.join(OUT_DIR, split, label)
        os.makedirs(out_dir, exist_ok=True)

        try:
            img = Image.open(src).convert("RGB")

            # Resize only (NO GPU)
            img = transform(img)

            # Unique filename to avoid overwrite
            filename = str(uuid.uuid4()) + ".jpg"
            save_path = os.path.join(out_dir, filename)

            img.save(save_path)

        except Exception as e:
            continue


# ================= RUN =================
process(train_data, "train")
process(val_data, "val")
process(test_data, "test")

print(" CheXpert preprocessing completed successfully")