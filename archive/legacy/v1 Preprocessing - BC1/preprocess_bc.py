import os
import random
from PIL import Image

SOURCE_DIR = r"C:\Minor Dataset\Breast Cancer"
DEST_DIR   = r"C:\Minor Dataset\BC1\processed_data"

IMG_SIZE = (224, 224)
SPLITS = {'train': 0.7, 'val': 0.15, 'test': 0.15}

# collect all images per class
data = {'0': [], '1': []}

for folder in os.listdir(SOURCE_DIR):
    folder_path = os.path.join(SOURCE_DIR, folder)
    if not os.path.isdir(folder_path):
        continue

    for cls in ['0', '1']:
        cls_path = os.path.join(folder_path, cls)
        if os.path.exists(cls_path):
            for img in os.listdir(cls_path):
                data[cls].append(os.path.join(cls_path, img))

# split and process
for cls, images in data.items():
    random.shuffle(images)
    total = len(images)

    train_end = int(0.7 * total)
    val_end = train_end + int(0.15 * total)

    split_files = {
        'train': images[:train_end],
        'val': images[train_end:val_end],
        'test': images[val_end:]
    }

    for split, files in split_files.items():
        out_dir = os.path.join(DEST_DIR, split, cls)
        os.makedirs(out_dir, exist_ok=True)

        for src in files:
            img_name = os.path.basename(src)
            dst = os.path.join(out_dir, img_name)

            try:
                img = Image.open(src).convert("RGB")
                img = img.resize(IMG_SIZE)
                img.save(dst)
            except:
                pass

print(" Breast Cancer preprocessing completed successfully")