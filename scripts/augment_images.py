"""
augment_images.py
=================
outputs/images'taki temiz render'lara hafif kamera simulasyonu basar:
  - Gaussian blur (lens/odak yumusamasi)
  - Sensor gurultusu (karincalanma)
  - Hafif kontrast/parlaklik oynamasi

Sonuclar outputs_blur/images'a yazilir, etiketler AYNEN kopyalanir
(blur kutuyu kaydirmaz). Dosya adlari degismez -> train_yolo.py'nin
seed'li split'i iki sette de AYNI boluneceginden karsilastirma temizdir.

Kullanim:
    pip install pillow numpy
    python scripts\\augment_images.py
"""

import os
import random
import shutil

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

SEED = 42
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_IMG = os.path.join(BASE, "outputs", "images")
SRC_LBL = os.path.join(BASE, "outputs", "labels")
DST_IMG = os.path.join(BASE, "outputs_blur", "images")
DST_LBL = os.path.join(BASE, "outputs_blur", "labels")

# Siddet araliklari — "hafif" kasitli: amac bozmak degil, kamerayi taklit etmek
BLUR_RADIUS = (0.4, 1.3)     # piksel
NOISE_SIGMA = (2.0, 7.0)     # 0-255 olceginde std
CONTRAST = (0.88, 1.08)
BRIGHTNESS = (0.92, 1.08)


def augment(img: Image.Image) -> Image.Image:
    img = img.filter(ImageFilter.GaussianBlur(random.uniform(*BLUR_RADIUS)))

    img = ImageEnhance.Contrast(img).enhance(random.uniform(*CONTRAST))
    img = ImageEnhance.Brightness(img).enhance(random.uniform(*BRIGHTNESS))

    arr = np.asarray(img).astype(np.float32)
    arr += np.random.normal(0.0, random.uniform(*NOISE_SIGMA), arr.shape)
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def main():
    random.seed(SEED)
    np.random.seed(SEED)

    os.makedirs(DST_IMG, exist_ok=True)
    os.makedirs(DST_LBL, exist_ok=True)

    images = sorted(f for f in os.listdir(SRC_IMG) if f.lower().endswith(".png"))
    if not images:
        print(f"Goruntu bulunamadi: {SRC_IMG}")
        return

    for i, fname in enumerate(images, 1):
        img = Image.open(os.path.join(SRC_IMG, fname)).convert("RGB")
        augment(img).save(os.path.join(DST_IMG, fname))

        base = os.path.splitext(fname)[0] + ".txt"
        lbl = os.path.join(SRC_LBL, base)
        if os.path.exists(lbl):
            shutil.copy(lbl, os.path.join(DST_LBL, base))

        if i % 50 == 0 or i == len(images):
            print(f"  {i}/{len(images)}")

    print(f"Bitti -> {DST_IMG}")
    print("Simdi: python scripts\\train_yolo.py --src outputs_blur")


if __name__ == "__main__":
    main()