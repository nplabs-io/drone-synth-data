"""
train_yolo.py
=============
Sentetik veriyle YOLO modeli egitir. Ultralytics kutuphanesi gerekir:

    pip install ultralytics

outputs/images + outputs/labels ciftlerini train/val olarak boler,
dataset.yaml uretir, yolov8n egitir ve mAP'i raporlar.

Kullanim:
    python scripts/train_yolo.py               # varsayilan 50 epoch
    python scripts/train_yolo.py --epochs 100
"""

import os
import sys
import random
import shutil
import yaml
from ultralytics import YOLO

OUTPUTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "outputs")
if "--src" in sys.argv:
    OUTPUTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                           sys.argv[sys.argv.index("--src") + 1])
DATASET_DIR = os.path.join(os.path.dirname(OUTPUTS), "dataset")
VAL_SPLIT = 0.2
SEED = 42  # sabit split: blur oncesi/sonrasi mAP karsilastirmasi icin sart


def build_dataset():
    """outputs/images + outputs/labels'i train/val klasorlerine boler.

    - Etiketi olmayan goruntuleri atlar (uyari basar, cokmez)
    - Prefix bazli stratified split: 'drone_' ve 'thermal_' gruplari
      ayri ayri bolunur, val'e ikisinden de ornek duser
    - Eski dataset/ klasorunu siler (parti karismasin)
    """
    random.seed(SEED)
    img_dir = os.path.join(OUTPUTS, "images")
    lbl_dir = os.path.join(OUTPUTS, "labels")

    images = sorted(f for f in os.listdir(img_dir) if f.endswith(".png"))
    if not images:
        sys.exit(f"Goruntu bulunamadi: {img_dir}")

    valid, missing = [], []
    for fname in images:
        base = os.path.splitext(fname)[0]
        if os.path.exists(os.path.join(lbl_dir, base + ".txt")):
            valid.append(fname)
        else:
            missing.append(fname)
    if missing:
        print(f"UYARI: {len(missing)} goruntunun etiketi yok, atlandi "
              f"(ornek: {missing[0]}) — pipeline'i kontrol et.")

    # prefix bazli grupla (drone_ / thermal_ ...)
    groups = {}
    for fname in valid:
        prefix = fname.split("_")[0]
        groups.setdefault(prefix, []).append(fname)

    train_set, val_set = [], []
    for prefix, files in sorted(groups.items()):
        random.shuffle(files)
        n_val = max(1, int(len(files) * VAL_SPLIT))
        val_set += files[:n_val]
        train_set += files[n_val:]
        print(f"  {prefix}: {len(files)} goruntu -> train {len(files)-n_val}, val {n_val}")

    # temiz basla
    if os.path.isdir(DATASET_DIR):
        shutil.rmtree(DATASET_DIR)

    for split, files in [("train", train_set), ("val", val_set)]:
        img_out = os.path.join(DATASET_DIR, "images", split)
        lbl_out = os.path.join(DATASET_DIR, "labels", split)
        os.makedirs(img_out, exist_ok=True)
        os.makedirs(lbl_out, exist_ok=True)
        for fname in files:
            base = os.path.splitext(fname)[0]
            shutil.copy(os.path.join(img_dir, fname), os.path.join(img_out, fname))
            shutil.copy(os.path.join(lbl_dir, base + ".txt"), os.path.join(lbl_out, base + ".txt"))

    yaml_path = os.path.join(DATASET_DIR, "dataset.yaml")
    with open(yaml_path, "w") as f:
        yaml.dump({
            "path": DATASET_DIR,
            "train": "images/train",
            "val": "images/val",
            "names": {0: "drone"},
        }, f)
    print(f"Toplam: train {len(train_set)}, val {len(val_set)}")
    return yaml_path


def train(yaml_path, epochs=50):
    # yolov8n.pt: en kucuk/hizli model, ilk denemeler icin ideal.
    # Daha sonra yolov8s.pt / yolov8m.pt ile dogruluk artirilabilir.
    model = YOLO("yolov8n.pt")
    model.train(
        data=yaml_path,
        epochs=epochs,
        imgsz=640,
        patience=10,
        device=0,       # RTX 4070
        batch=16,
        seed=SEED,
    )
    return model


def report(model, yaml_path):
    """Egitim sonrasi val metriklerini net bas — satis sayfasinin cekirdegi."""
    metrics = model.val(data=yaml_path)
    print("\n" + "=" * 40)
    print(f"mAP50      : {metrics.box.map50:.4f}")
    print(f"mAP50-95   : {metrics.box.map:.4f}")
    print(f"Precision  : {metrics.box.mp:.4f}")
    print(f"Recall     : {metrics.box.mr:.4f}")
    print("=" * 40)


if __name__ == "__main__":
    epochs = 50
    if "--epochs" in sys.argv:
        epochs = int(sys.argv[sys.argv.index("--epochs") + 1])

    yaml_path = build_dataset()
    print(f"Dataset hazir: {yaml_path}")
    model = train(yaml_path, epochs=epochs)
    report(model, yaml_path)
    print("Egitim tamamlandi. Detaylar runs/detect/train* klasorunde.")