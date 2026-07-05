import os
import random
import shutil
import yaml
from ultralytics import YOLO
 
OUTPUTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "outputs")
DATASET_DIR = os.path.join(os.path.dirname(OUTPUTS), "dataset")
VAL_SPLIT = 0.2
 
 
def build_dataset():
    """outputs/images + outputs/labels'i train/val klasorlerine boler."""
    images = sorted(f for f in os.listdir(os.path.join(OUTPUTS, "images")) if f.endswith(".png"))
    random.shuffle(images)
    n_val = max(1, int(len(images) * VAL_SPLIT))
    val_set, train_set = images[:n_val], images[n_val:]
 
    for split, files in [("train", train_set), ("val", val_set)]:
        img_out = os.path.join(DATASET_DIR, "images", split)
        lbl_out = os.path.join(DATASET_DIR, "labels", split)
        os.makedirs(img_out, exist_ok=True)
        os.makedirs(lbl_out, exist_ok=True)
        for fname in files:
            base = os.path.splitext(fname)[0]
            shutil.copy(os.path.join(OUTPUTS, "images", fname), os.path.join(img_out, fname))
            shutil.copy(os.path.join(OUTPUTS, "labels", base + ".txt"), os.path.join(lbl_out, base + ".txt"))
 
    yaml_path = os.path.join(DATASET_DIR, "dataset.yaml")
    with open(yaml_path, "w") as f:
        yaml.dump({
            "path": DATASET_DIR,
            "train": "images/train",
            "val": "images/val",
            "names": {0: "drone"},
        }, f)
    return yaml_path
 
 
def train(yaml_path, epochs=50):
    # yolov8n.pt: en kucuk/hizli model, ilk denemeler icin ideal.
    # Daha sonra yolov8s.pt / yolov8m.pt ile dogruluk artirilabilir.
    model = YOLO("yolov8n.pt")
    model.train(data=yaml_path, epochs=epochs, imgsz=640, patience=10)
    return model
 
 
if __name__ == "__main__":
    yaml_path = build_dataset()
    print(f"Dataset hazir: {yaml_path}")
    model = train(yaml_path)
    print("Egitim tamamlandi. Sonuclar runs/detect/train* klasorunde.")