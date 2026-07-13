"""
augment_images.py — v5a
=======================
outputs_merged'daki temiz render'lara kamera + hava simulasyonu basar:
  - Gaussian blur, sensor gurultusu, kontrast/parlaklik (v1'den beri var)
  - YENI: sis, yagmur, kar, JPEG artefakti, renk kaymasi
Termal goruntuler SADECE blur+gurultu+JPEG alir (sis/renk termalde fiziksel sacmalik).

Sonuclar outputs_v5a/'ya yazilir, etiketler aynen kopyalanir.

Kullanim:
    python scripts\\augment_images.py
"""

import io
import os
import random
import shutil

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter

SEED = 42
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_IMG = os.path.join(BASE, "outputs_merged_v5b", "images")
SRC_LBL = os.path.join(BASE, "outputs_merged_v5b", "labels")
DST_IMG = os.path.join(BASE, "outputs_v5b", "images")
DST_LBL = os.path.join(BASE, "outputs_v5b", "labels")

# Kamera simulasyonu (v1'den beri)
BLUR_RADIUS = (0.4, 1.3)
NOISE_SIGMA = (2.0, 7.0)
CONTRAST = (0.88, 1.08)
BRIGHTNESS = (0.92, 1.08)

# YENI: hava + sikistirma
FOG_PROB = 0.35
FOG_STRENGTH = (0.12, 0.40)
RAIN_PROB = 0.12
SNOW_PROB = 0.12
JPEG_PROB = 0.50
JPEG_QUALITY = (45, 85)
COLOR_SHIFT = (0.85, 1.12)


def add_fog(img, strength):
    veil = Image.new("RGB", img.size, (235, 235, 240))
    img = Image.blend(img, veil, strength)
    return ImageEnhance.Contrast(img).enhance(1.0 - strength * 0.4)


def add_rain(img):
    overlay = Image.new("L", img.size, 0)
    d = ImageDraw.Draw(overlay)
    slope = random.uniform(-0.35, 0.35)
    length = random.randint(8, 20)
    for _ in range(random.randint(60, 200)):
        x, y = random.uniform(0, img.width), random.uniform(0, img.height)
        d.line([x, y, x + length * slope, y + length],
               fill=random.randint(90, 160), width=1)
    overlay = overlay.filter(ImageFilter.GaussianBlur(0.6))
    streak_color = Image.new("RGB", img.size, (200, 205, 215))
    return Image.composite(streak_color, img, overlay)


def add_snow(img):
    overlay = Image.new("L", img.size, 0)
    d = ImageDraw.Draw(overlay)
    for _ in range(random.randint(150, 500)):
        x, y = random.uniform(0, img.width), random.uniform(0, img.height)
        r = random.uniform(0.5, 2.0)
        d.ellipse([x - r, y - r, x + r, y + r], fill=random.randint(120, 220))
    overlay = overlay.filter(ImageFilter.GaussianBlur(0.8))
    flake_color = Image.new("RGB", img.size, (245, 245, 250))
    return Image.composite(flake_color, img, overlay)


def add_jpeg_artifact(img):
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=random.randint(*JPEG_QUALITY))
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def augment(img: Image.Image, is_thermal: bool) -> Image.Image:
    img = img.filter(ImageFilter.GaussianBlur(random.uniform(*BLUR_RADIUS)))
    img = ImageEnhance.Contrast(img).enhance(random.uniform(*CONTRAST))
    img = ImageEnhance.Brightness(img).enhance(random.uniform(*BRIGHTNESS))

    if not is_thermal:
        img = ImageEnhance.Color(img).enhance(random.uniform(*COLOR_SHIFT))
        if random.random() < FOG_PROB:
            img = add_fog(img, random.uniform(*FOG_STRENGTH))
        r = random.random()
        if r < RAIN_PROB:
            img = add_rain(img)
        elif r < RAIN_PROB + SNOW_PROB:
            img = add_snow(img)

    arr = np.asarray(img).astype(np.float32)
    arr += np.random.normal(0.0, random.uniform(*NOISE_SIGMA), arr.shape)
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))

    if random.random() < JPEG_PROB:
        img = add_jpeg_artifact(img)
    return img


def main():
    random.seed(SEED)
    np.random.seed(SEED)

    os.makedirs(DST_IMG, exist_ok=True)
    os.makedirs(DST_LBL, exist_ok=True)

    images = sorted(f for f in os.listdir(SRC_IMG) if f.lower().endswith(".png"))
    if not images:
        print(f"Goruntu bulunamadi: {SRC_IMG}")
        return

    n_thermal = 0
    for i, fname in enumerate(images, 1):
        img = Image.open(os.path.join(SRC_IMG, fname)).convert("RGB")
        is_thermal = "thermal" in fname.lower()
        n_thermal += is_thermal
        augment(img, is_thermal).save(os.path.join(DST_IMG, fname))

        base = os.path.splitext(fname)[0] + ".txt"
        lbl = os.path.join(SRC_LBL, base)
        if os.path.exists(lbl):
            shutil.copy(lbl, os.path.join(DST_LBL, base))

        if i % 50 == 0 or i == len(images):
            print(f"  {i}/{len(images)}")

    print(f"Bitti -> {DST_IMG}")
    print(f"  toplam: {len(images)}  termal (hava efekti YOK): {n_thermal}")
    print("Simdi: python scripts\\train_yolo.py --src outputs_v5a --epochs 50")


if __name__ == "__main__":
    main()