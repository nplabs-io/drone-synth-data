"""Gercek test setinden yakin-cekim/urun fotograflarini eler.
Kutusu goruntunun %35'inden buyuk olan goruntuler atilir.
Sonuc: real_test_curated\ klasoru (surveillance-benzeri goruntuler)."""
import os
import shutil

SRC = r"D:\Program Files(19)\drone-synth-data\real_test\all dataset v2"
DST = r"D:\Program Files(19)\drone-synth-data\real_test_curated"
MAX_BOX = 0.35  # genislik veya yukseklik bunu asarsa = yakin cekim, ele

kept, dropped = 0, 0
for split in ["test", "valid"]:
    for sub in ["images", "labels"]:
        os.makedirs(os.path.join(DST, split, sub), exist_ok=True)

    lbl_dir = os.path.join(SRC, split, "labels")
    img_dir = os.path.join(SRC, split, "images")
    for lf in os.listdir(lbl_dir):
        if not lf.endswith(".txt"):
            continue
        with open(os.path.join(lbl_dir, lf)) as f:
            lines = [ln.split() for ln in f if ln.strip()]
        # bos etiket (negatif) kalsin; buyuk kutulu olanlar elensin
        if any(float(p[3]) > MAX_BOX or float(p[4]) > MAX_BOX for p in lines):
            dropped += 1
            continue
        base = os.path.splitext(lf)[0]
        img = next((base + e for e in (".jpg", ".jpeg", ".png")
                    if os.path.exists(os.path.join(img_dir, base + e))), None)
        if img is None:
            continue
        shutil.copy(os.path.join(img_dir, img), os.path.join(DST, split, "images", img))
        shutil.copy(os.path.join(lbl_dir, lf), os.path.join(DST, split, "labels", lf))
        kept += 1

print(f"Tutulan: {kept}  Elenen (yakin cekim): {dropped}")