import os
import pandas as pd
import random
from PIL import Image

IMG_SIZE = (224, 224)
RAW_IMG_DIR = r"C:\Minor Dataset\DR1\raw_data\train_images"
CSV_PATH    = r"C:\Minor Dataset\DR1\raw_data\train.csv"
OUT_DIR = "processed_data"

splits = {'train':0.7, 'val':0.15, 'test':0.15}

df = pd.read_csv(CSV_PATH)
df = df.sample(frac=1).reset_index(drop=True)  # shuffle

total = len(df)
train_end = int(0.7 * total)
val_end = train_end + int(0.15 * total)

split_df = {
    'train': df[:train_end],
    'val': df[train_end:val_end],
    'test': df[val_end:]
}

for split, data in split_df.items():
    for _, row in data.iterrows():
        label = str(row['diagnosis'])
        img_name = row['id_code'] + ".png"

        src = os.path.join(RAW_IMG_DIR, img_name)
        dst_dir = os.path.join(OUT_DIR, split, label)
        os.makedirs(dst_dir, exist_ok=True)

        try:
            img = Image.open(src).convert("RGB")
            img = img.resize(IMG_SIZE)
            img.save(os.path.join(dst_dir, img_name))
        except:
            pass