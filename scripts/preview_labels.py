"""
preview_labels.py
=================
<src>/images + <src>/labels ciftlerini okur, YOLO kutusunu goruntunun
uzerine cizer ve <src>/preview/ klasorune kaydeder. Etiketleri gozle
toplu dogrulamak icin.

Blender'a GEREK YOK:
    python scripts/preview_labels.py                      # varsayilan: outputs
    python scripts/preview_labels.py --src outputs_dtest

Bos etiketli (negatif ornek) goruntulere "NEGATIF" yazar.
"""

import argparse
import os

from PIL import Image, ImageDraw

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BOX_COLOR = (255, 40, 40)   # kirmizi
LINE_WIDTH = 2


def yolo_to_pixels(x_c, y_c, w, h, img_w, img_h):
    """YOLO (0-1, merkez+boyut) -> piksel (sol-ust, sag-alt)."""
    x1 = (x_c - w / 2) * img_w
    y1 = (y_c - h / 2) * img_h
    x2 = (x_c + w / 2) * img_w
    y2 = (y_c + h / 2) * img_h
    return x1, y1, x2, y2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="outputs", help="images/ ve labels/ iceren klasor")
    args = ap.parse_args()
    src = args.src if os.path.isabs(args.src) else os.path.join(BASE, args.src)
    img_dir = os.path.join(src, "images")
    label_dir = os.path.join(src, "labels")
    preview_dir = os.path.join(src, "preview")

    os.makedirs(preview_dir, exist_ok=True)
    images = sorted(f for f in os.listdir(img_dir) if f.lower().endswith(".png"))
    if not images:
        print(f"Goruntu bulunamadi: {img_dir}")
        return

    n_boxed, n_negative, n_missing = 0, 0, 0
    for fname in images:
        base = os.path.splitext(fname)[0]
        label_path = os.path.join(label_dir, base + ".txt")

        img = Image.open(os.path.join(img_dir, fname)).convert("RGB")
        draw = ImageDraw.Draw(img)

        if not os.path.exists(label_path):
            draw.text((10, 10), "ETIKET YOK!", fill=BOX_COLOR)
            n_missing += 1
        else:
            with open(label_path) as f:
                lines = [ln.strip() for ln in f if ln.strip()]
            if not lines:
                draw.text((10, 10), "NEGATIF (bos etiket)", fill=BOX_COLOR)
                n_negative += 1
            else:
                for ln in lines:
                    parts = ln.split()
                    cls, x_c, y_c, w, h = parts[0], *map(float, parts[1:5])
                    box = yolo_to_pixels(x_c, y_c, w, h, img.width, img.height)
                    draw.rectangle(box, outline=BOX_COLOR, width=LINE_WIDTH)
                    draw.text((box[0], max(0, box[1] - 14)), f"cls {cls}", fill=BOX_COLOR)
                n_boxed += 1

        img.save(os.path.join(preview_dir, fname))

    print(f"Bitti -> {preview_dir}")
    print(f"  kutulu: {n_boxed}  negatif: {n_negative}  etiketsiz: {n_missing}")
    if n_missing:
        print("  UYARI: etiketsiz goruntu var — pipeline'da sorun olabilir!")


if __name__ == "__main__":
    main()