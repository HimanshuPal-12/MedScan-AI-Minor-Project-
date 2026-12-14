"""Cleanup script: Move unnecessary files to 'Removed Files' folder."""
import os
import shutil

BASE = r"C:\Minor Dataset"
REMOVED = os.path.join(BASE, "Removed Files")
os.makedirs(REMOVED, exist_ok=True)

moved = []

def safe_move(src, dest_name=None):
    """Move src to Removed Files folder."""
    if not os.path.exists(src):
        print(f"  SKIP (not found): {src}")
        return
    name = dest_name or os.path.basename(src)
    dest = os.path.join(REMOVED, name)
    # Handle name conflicts
    if os.path.exists(dest):
        i = 2
        base, ext = os.path.splitext(name) if os.path.isfile(src) else (name, "")
        while os.path.exists(dest):
            dest = os.path.join(REMOVED, f"{base}_{i}{ext}")
            i += 1
    try:
        shutil.move(src, dest)
        moved.append((os.path.basename(src), name))
        print(f"  MOVED: {src} -> {dest}")
    except Exception as e:
        print(f"  ERROR moving {src}: {e}")

print("=" * 60)
print("STEP 1: Moving raw datasets (original source data)")
print("=" * 60)
for folder in ["Brain Tumor", "Breast Cancer", "Chest X-Ray", "Diabetic Retinopathy"]:
    safe_move(os.path.join(BASE, folder), f"Raw Dataset - {folder}")

print("\n" + "=" * 60)
print("STEP 2: Moving v1 preprocessing pipelines")
print("=" * 60)
for folder in ["BC1", "BT1", "CX1", "DR1"]:
    safe_move(os.path.join(BASE, folder), f"v1 Preprocessing - {folder}")

print("\n" + "=" * 60)
print("STEP 3: Moving old training code + models")
print("=" * 60)
safe_move(os.path.join(BASE, "Training"), "v1 Training (Legacy)")

print("\n" + "=" * 60)
print("STEP 4: Moving Research Paper + Presentation files")
print("=" * 60)
safe_move(os.path.join(BASE, "Research Paper"))
safe_move(os.path.join(BASE, "Project Presentation Template.pptx"))
safe_move(os.path.join(BASE, "analyze_template.py"))
safe_move(os.path.join(BASE, "generate_ppt.py"))

print("\n" + "=" * 60)
print("STEP 5: Moving processed datasets from New Training")
print("=" * 60)
for sub in ["BT", "CX", "DR", "BC"]:
    for pdir in os.listdir(os.path.join(BASE, "New Training", sub)):
        if pdir.startswith("processed_data"):
            safe_move(
                os.path.join(BASE, "New Training", sub, pdir),
                f"Processed Data - {sub} - {pdir}"
            )

print("\n" + "=" * 60)
print("STEP 6: Moving individual README files (will create unified one)")
print("=" * 60)
for sub in ["BT", "CX", "DR", "BC"]:
    readme = os.path.join(BASE, "New Training", sub, "README.md")
    if os.path.exists(readme):
        safe_move(readme, f"README_{sub}.md")

print("\n" + "=" * 60)
print("STEP 7: Removing __pycache__ and .vscode")
print("=" * 60)
for root, dirs, files in os.walk(BASE):
    if "Removed Files" in root:
        continue
    for d in dirs:
        if d in ("__pycache__", ".vscode"):
            path = os.path.join(root, d)
            shutil.rmtree(path)
            print(f"  DELETED: {path}")

print("\n" + "=" * 60)
print(f"\nDONE! Total items moved: {len(moved)}")
print("=" * 60)
for orig, dest in moved:
    print(f"  {orig:40s} -> Removed Files/{dest}")
