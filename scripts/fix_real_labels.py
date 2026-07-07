"""Gercek test setindeki tum siniflari 0'a indirger (Dron/Dron2 -> drone)."""
import os

REAL_DIR = r"D:\Program Files(19)\drone-synth-data\real_test\all dataset v2"

changed = 0
for split in ["train", "valid", "test"]:
    lbl_dir = os.path.join(REAL_DIR, split, "labels")
    if not os.path.isdir(lbl_dir):
        print(f"atlandi (yok): {lbl_dir}")
        continue
    for fname in os.listdir(lbl_dir):
        if not fname.endswith(".txt"):
            continue
        path = os.path.join(lbl_dir, fname)
        with open(path) as f:
            lines = [ln.split() for ln in f if ln.strip()]
        new = ["0 " + " ".join(parts[1:]) for parts in lines]
        with open(path, "w") as f:
            f.write("\n".join(new) + ("\n" if new else ""))
        changed += 1
print(f"Bitti: {changed} etiket dosyasi tek sinifa indirildi.")