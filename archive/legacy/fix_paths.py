"""Simple brute-force path replacement in all .py files."""
import os

BASE = r"C:\Minor Dataset\New Training"

count = 0
for root, dirs, files in os.walk(BASE):
    for fname in files:
        if not fname.endswith(".py"):
            continue
        fpath = os.path.join(root, fname)
        with open(fpath, "r", encoding="utf-8") as f:
            content = f.read()
        original = content
        
        # Get the disease subfolder name (BT, CX, DR, BC) or root
        rel = os.path.relpath(root, BASE)  # "BT", "CX", "DR", "BC", or "."
        
        if rel == ".":
            # Root level scripts (generate_final_plots.py)
            # Replace paths pointing to New Training subdirs
            content = content.replace(r'r"C:\Minor Dataset\New Training\BT"', 'os.path.join(SCRIPT_DIR, "BT")')
            content = content.replace(r'r"C:\Minor Dataset\New Training\CX"', 'os.path.join(SCRIPT_DIR, "CX")')
            content = content.replace(r'r"C:\Minor Dataset\New Training\DR"', 'os.path.join(SCRIPT_DIR, "DR")')
            content = content.replace(r'r"C:\Minor Dataset\New Training\BC"', 'os.path.join(SCRIPT_DIR, "BC")')
            content = content.replace(r'r"C:\Minor Dataset\New Training"', 'SCRIPT_DIR')
        else:
            disease = rel
            # Replace self-referencing paths (most common)
            content = content.replace(f'r"C:\\Minor Dataset\\New Training\\{disease}\\', 'os.path.join(SCRIPT_DIR, "')
            content = content.replace(f'r"C:\\Minor Dataset\\New Training\\{disease}"', 'SCRIPT_DIR')
            
            # Replace paths to New Training root (DR files sometimes point there)
            content = content.replace(r'r"C:\Minor Dataset\New Training\processed_data', 'os.path.join(SCRIPT_DIR, "processed_data')
            content = content.replace(r'r"C:\Minor Dataset\New Training\DenseNet121', 'os.path.join(SCRIPT_DIR, "DenseNet121')
            content = content.replace(r'r"C:\Minor Dataset\New Training\MC_results', 'os.path.join(SCRIPT_DIR, "MC_results')
            content = content.replace(r'r"C:\Minor Dataset\New Training\coverage', 'os.path.join(SCRIPT_DIR, "coverage')
            content = content.replace(r'r"C:\Minor Dataset\New Training"', 'SCRIPT_DIR')
            
            # Replace old source data paths
            content = content.replace(r'r"C:\Minor Dataset\BC1\processed_data"', 'os.path.join(os.path.dirname(SCRIPT_DIR), "BC1", "processed_data")  # Update path to raw data')
            content = content.replace(r'r"C:\Minor Dataset\CX1\processed_data"', 'os.path.join(os.path.dirname(SCRIPT_DIR), "CX1", "processed_data")  # Update path to raw data')
            content = content.replace(r'r"C:\Minor Dataset\DR1\raw_data\train.csv"', 'os.path.join(os.path.dirname(SCRIPT_DIR), "DR1", "raw_data", "train.csv")  # Update path to raw data')
            content = content.replace(r'r"C:\Minor Dataset\DR1\raw_data\train_images"', 'os.path.join(os.path.dirname(SCRIPT_DIR), "DR1", "raw_data", "train_images")  # Update path to raw data')
            content = content.replace(r'r"C:\Minor Dataset\Brain Tumor\Training"', 'os.path.join(os.path.dirname(SCRIPT_DIR), "Brain Tumor", "Training")  # Update path to raw data')
            content = content.replace(r'r"C:\Minor Dataset\Brain Tumor\Testing"', 'os.path.join(os.path.dirname(SCRIPT_DIR), "Brain Tumor", "Testing")  # Update path to raw data')
        
        # Fix any leftover quotes from os.path.join(SCRIPT_DIR, "something")
        # The pattern os.path.join(SCRIPT_DIR, "something") should not end with another quote
        content = content.replace('os.path.join(SCRIPT_DIR, "processed_data_bc")', 'os.path.join(SCRIPT_DIR, "processed_data_bc")')
        
        # Clean up any double quotes issues: "something") that should be just something"
        # Fix: os.path.join(SCRIPT_DIR, "DenseNet121_BT.pth") — make sure quote pairing is correct
        
        if content != original:
            with open(fpath, "w", encoding="utf-8") as f:
                f.write(content)
            count += 1
            print(f"  FIXED: {os.path.relpath(fpath, BASE)}")

print(f"\nFixed {count} files")
