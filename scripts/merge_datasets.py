"""outputs_v1_blur + outputs_blur'u tek klasorde birlestirir (ad cakismasini cozer)."""
import os
import shutil

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SOURCES = {
    "v1": os.path.join(BASE, "outputs_v1_blur"),
    "v2": os.path.join(BASE, "outputs_blur"),
}
DST_IMG = os.path.join(BASE, "outputs_merged", "images")
DST_LBL = os.path.join(BASE, "outputs_merged", "labels")

os.makedirs(DST_IMG, exist_ok=True)
os.makedirs(DST_LBL, exist_ok=True)

total = 0
for tag, src in SOURCES.items():
    img_dir = os.path.join(src, "images")
    lbl_dir = os.path.join(src, "labels")
    if not os.path.isdir(img_dir):
        print(f"ATLANDI (yok): {img_dir}")
        continue
    n = 0
    for fname in os.listdir(img_dir):
        if not fname.lower().endswith(".png"):
            continue
        base, ext = os.path.splitext(fname)
        # drone_0001 -> dronev1_0001 (prefix'li stratified split korunur)
        prefix, rest = base.split("_", 1)
        new_base = f"{prefix}{tag}_{rest}"
        shutil.copy(os.path.join(img_dir, fname), os.path.join(DST_IMG, new_base + ext))
        lbl = os.path.join(lbl_dir, base + ".txt")
        if os.path.exists(lbl):
            shutil.copy(lbl, os.path.join(DST_LBL, new_base + ".txt"))
        n += 1
    print(f"{tag}: {n} goruntu")
    total += n

print(f"Toplam: {total} -> {DST_IMG}")