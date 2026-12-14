import os
import random
from PIL import Image

SOURCE_DIR = r"C:\Minor Dataset\BT1\raw_data\Training"
DEST_DIR   = r"C:\Minor Dataset\BT1\processed_data"

IMG_SIZE = (224, 224)
SPLITS = {'train': 0.7, 'val': 0.15, 'test': 0.15}

classes = os.listdir(SOURCE_DIR)

for cls in classes:
    cls_path = os.path.join(SOURCE_DIR, cls)
    images = os.listdir(cls_path)
    random.shuffle(images)

    total = len(images)
    train_end = int(SPLITS['train'] * total)
    val_end = train_end + int(SPLITS['val'] * total)

    split_files = {
        'train': images[:train_end],
        'val': images[train_end:val_end],
        'test': images[val_end:]
    }

    for split, files in split_files.items():
        out_dir = os.path.join(DEST_DIR, split, cls)
        os.makedirs(out_dir, exist_ok=True)

        for img_name in files:
            src = os.path.join(cls_path, img_name)
            dst = os.path.join(out_dir, img_name)

            try:
                img = Image.open(src).convert("RGB")
                img = img.resize(IMG_SIZE)
                img.save(dst)
            except:
                pass

print("✅ Brain Tumor preprocessing completed")