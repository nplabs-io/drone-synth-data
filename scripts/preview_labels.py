"""
preview_labels.py
=================
outputs/images + outputs/labels ciftlerini okur, YOLO kutusunu goruntunun
uzerine cizer ve outputs/preview/ klasorune kaydeder. Etiketleri gozle
toplu dogrulamak icin.

Blender'a GEREK YOK — normal Python ile calisir:

    pip install pillow --break-system-packages
    python scripts/preview_labels.py

Bos etiketli (negatif ornek) goruntulere "NEGATIF" yazar, boylece
onlar da gozden gecirilebilir.
"""

import os

from PIL import Image, ImageDraw

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IMG_DIR = os.path.join(BASE, "outputs", "images")
LABEL_DIR = os.path.join(BASE, "outputs", "labels")
PREVIEW_DIR = os.path.join(BASE, "outputs", "preview")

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
    os.makedirs(PREVIEW_DIR, exist_ok=True)
    images = sorted(f for f in os.listdir(IMG_DIR) if f.lower().endswith(".png"))
    if not images:
        print(f"Goruntu bulunamadi: {IMG_DIR}")
        return

    n_boxed, n_negative, n_missing = 0, 0, 0
    for fname in images:
        base = os.path.splitext(fname)[0]
        label_path = os.path.join(LABEL_DIR, base + ".txt")

        img = Image.open(os.path.join(IMG_DIR, fname)).convert("RGB")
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

        img.save(os.path.join(PREVIEW_DIR, fname))

    print(f"Bitti -> {PREVIEW_DIR}")
    print(f"  kutulu: {n_boxed}  negatif: {n_negative}  etiketsiz: {n_missing}")
    if n_missing:
        print("  UYARI: etiketsiz goruntu var — pipeline'da sorun olabilir!")


if __name__ == "__main__":
    main()