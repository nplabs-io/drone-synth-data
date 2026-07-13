"""outputs (yeni v5b partisi) + outputs_merged (eski 817) -> outputs_merged_v5b.
Ad cakismasi kaynak-tag ile cozulur; eski setler ezilmez."""
import os
import shutil

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SOURCES = {
    # tag: kaynak klasor
    "old": os.path.join(BASE, "outputs_merged"),   # eski 817 (v3 seti)
    "v5b": os.path.join(BASE, "outputs"),           # yeni 2650 parti
}
DST_IMG = os.path.join(BASE, "outputs_merged_v5b", "images")
DST_LBL = os.path.join(BASE, "outputs_merged_v5b", "labels")

os.makedirs(DST_IMG, exist_ok=True)
os.makedirs(DST_LBL, exist_ok=True)

total = 0
for tag, src in SOURCES.items():
    img_dir = os.path.join(src, "images")
    lbl_dir = os.path.join(src, "labels")
    if not os.path.isdir(img_dir):
        print(f"ATLANDI (yok): {img_dir}")
        continue
    n, no_lbl = 0, 0
    for fname in os.listdir(img_dir):
        if not fname.lower().endswith(".png"):
            continue
        base, ext = os.path.splitext(fname)
        # prefix'i koru (stratified split icin), araya kaynak-tag ekle:
        # drone_0001 -> drone_v5b_0001 ; thermalv2_0005 -> thermalv2_old_0005
        prefix, rest = base.split("_", 1)
        new_base = f"{prefix}_{tag}_{rest}"
        shutil.copy(os.path.join(img_dir, fname), os.path.join(DST_IMG, new_base + ext))
        lbl = os.path.join(lbl_dir, base + ".txt")
        if os.path.exists(lbl):
            shutil.copy(lbl, os.path.join(DST_LBL, new_base + ".txt"))
        else:
            no_lbl += 1
        n += 1
    print(f"{tag}: {n} goruntu ({no_lbl} etiketsiz)")
    total += n

print(f"Toplam: {total} -> {DST_IMG}")