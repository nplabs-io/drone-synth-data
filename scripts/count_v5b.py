"""
count_v5b.py — TEK KULLANIMLIK
outputs_merged_v5b'deki goruntuleri sayar: prefix, termal mi (kanallar esit mi),
etiket bos mu. Kutulu karelerde hedef boyu (uzun kenar, 640 px) ve
ortalama parlaklik da raporlanir.

Kullanim (proje kokunden):
    python scripts\\count_v5b.py
"""
import os
from collections import defaultdict

import numpy as np
from PIL import Image

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(BASE, "outputs_merged_v5b")
IMG = os.path.join(SRC, "images")
LBL = os.path.join(SRC, "labels")
GRAY_TOL = 2.0   # kanal farki ortalamasi bunun altindaysa "gri" (termal) sayilir


def analyse(path):
    a = np.asarray(Image.open(path).convert("RGB"), dtype=np.int16)
    diff = (np.abs(a[..., 0] - a[..., 1]) + np.abs(a[..., 1] - a[..., 2])).mean()
    return diff < GRAY_TOL, float(a.mean())


def main():
    files = sorted(f for f in os.listdir(IMG) if f.lower().endswith(".png"))
    if not files:
        raise SystemExit(f"Goruntu yok: {IMG}")

    stats = defaultdict(lambda: {"n": 0, "bright": [], "px": [], "ornek": ""})
    for i, f in enumerate(files, 1):
        prefix = f.split("_")[0]
        gray, mean = analyse(os.path.join(IMG, f))
        lp = os.path.join(LBL, os.path.splitext(f)[0] + ".txt")
        if not os.path.exists(lp):
            lab, lines = "etiketsiz", []
        else:
            with open(lp) as fh:
                lines = [ln.split() for ln in fh if ln.strip()]
            lab = "kutulu" if lines else "bos"
        key = (prefix, "termal" if gray else "rgb", lab)
        s = stats[key]
        s["n"] += 1
        s["bright"].append(mean)
        s["ornek"] = s["ornek"] or f
        for p in lines:
            s["px"].append(max(float(p[3]), float(p[4])) * 640)
        if i % 500 == 0:
            print(f"  {i}/{len(files)}")

    print("\n" + "=" * 78)
    print(f"{'prefix':<12}{'tur':<8}{'etiket':<11}{'adet':>6}  "
          f"{'parlaklik(med)':>14}  {'hedef px min/med/max':>22}  ornek")
    print("-" * 78)
    for key in sorted(stats):
        s = stats[key]
        b = sorted(s["bright"])
        px = sorted(s["px"])
        pxs = f"{px[0]:.0f}/{px[len(px)//2]:.0f}/{px[-1]:.0f}" if px else "-"
        print(f"{key[0]:<12}{key[1]:<8}{key[2]:<11}{s['n']:>6}  "
              f"{b[len(b)//2]:>14.1f}  {pxs:>22}  {s['ornek']}")
    print("=" * 78)
    print(f"Toplam: {len(files)}")

    bad = [k for k in stats if (k[0] == "thermal") != (k[1] == "termal")]
    if bad:
        print("UYARI: isim ile icerik uyusmuyor (termal adli ama renkli, ya da tersi):")
        for k in bad:
            print(f"  {k}: {stats[k]['n']} adet, ornek {stats[k]['ornek']}")


if __name__ == "__main__":
    main()