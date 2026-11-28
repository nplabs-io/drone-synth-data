"""
augment_images.py — v6
=======================
Temiz render'lara kamera + hava simulasyonu basar:
  - Gaussian blur, sensor gurultusu, kontrast/parlaklik
  - sis, yagmur, kar, JPEG artefakti, renk kaymasi
Termal goruntuler (adinda 'thermal' gecen) SADECE blur+gurultu+JPEG alir.

v6: --src ve --dst eklendi (eskiden sabit klasor). EFEKTLER v5b ILE AYNI.
Ayni dosya listesi + ayni seed -> her goruntuye ayni efekt degerleri.
Ikiz setlerde (outputs_v6_base / outputs_v6_dis) ayni adli goruntuler
birebir ayni blur/gurultu/JPEG ayarini alir.

v6.1: --sensor -> TERMAL goruntulere eski efektler yerine SENSOR MODELI uygulanir
(RGB goruntuler degismez). Adimlar, hepsi rastgele ARALIKTAN (SENSOR sozlugu):
  1. Sicaklik dengesi: cok sicak parcalar (motor, egzoz) bastirilir, gokyuzune
     ufka dogru ilinan egim eklenir.
  2. Optik bulaniklik + SENSOR COZUNURLUGU: 320-640 arasi rastgele kare.
  3. Gurultu (karincalanma) + sabit sutun/satir deseni (FPN). Tek kanal.
  4. Yerel ton esleme (termal kameralardaki detay vurgusu): gokyuzu-zemin farki
     bastirilir, kucuk detay korunur -> gokyuzu orta gri, ufuk ustunde koyu hale.
  5. AGC (kirp + germe + tavanli histogram esitleme), 640'a geri buyutme, JPEG.
Ayarlar her dosya icin DOSYA ADINDAN turetilen tohumla secilir: ikiz setlerde
ayni adli iki goruntu ayni sensor ayarlarini alir.
SENSOR araliklari 40 render + 40 finetune_pool karesiyle kalibre edildi (TEST'e bakilmadi).
Bilinen fark: render sahnelerinde ufuk/agac/bulut dokusu yok -> AGC duz gokyuzunde
gurultuyu buyutuyor; sensorlu karelerin cogu gercekten daha karincali. Ham gurultuyu
azaltmak bunu cozmuyor (AGC geri buyutuyor). Kaynak sahne icerigi, sensor degil.

Kullanim (proje kokunden):
    python scripts\\augment_images.py                                   # v5b varsayilani
    python scripts\\augment_images.py --src outputs_v6_base --dst outputs_v6_base_aug
    python scripts\\augment_images.py --src outputs_v6_base --dst outputs_v6_base_sensor --sensor
"""

import argparse
import hashlib
import io
import os
import random
import shutil

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter

SEED = 42
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Kamera simulasyonu (v1'den beri)
BLUR_RADIUS = (0.4, 1.3)
NOISE_SIGMA = (2.0, 7.0)
CONTRAST = (0.88, 1.08)
BRIGHTNESS = (0.92, 1.08)

# Hava + sikistirma
FOG_PROB = 0.35
FOG_STRENGTH = (0.12, 0.40)
RAIN_PROB = 0.12
SNOW_PROB = 0.12
JPEG_PROB = 0.50
JPEG_QUALITY = (45, 85)
COLOR_SHIFT = (0.85, 1.12)

# Termal sensor modeli (--sensor). Kalibrasyon: 40 render + 40 finetune_pool karesi,
# measure_ir olculeri (gokyuzu grisi, izgara deseni, parlaklik araligi) yakinlastirildi.
# Degerler "ham" dogrusal parlaklik biriminde (render: gokyuzu ~0.01-0.03, zemin ~0.04-0.12).
# (a, b) araligindan her goruntu icin rastgele secilir; "lu" = logaritmik esit secim.
SENSOR = {
    "hot_knee": (0.04, 0.07),        # bu degerin ustu "cok sicak": bastirilir
    "hot_gain": (0.14, 0.41),        # sicak fazlaliginin ne kadari kalsin
    "sky_grad": (3.5e-4, 1.0e-3),    # lu: ufka dogru ilinan gokyuzu egimi
    "blur": (0.4, 1.2),              # optik bulaniklik, 640 pikselde
    "res": (320, 640),               # sensor cozunurlugu (kare kenar)
    "noise": (1.4e-5, 3.4e-5),       # lu: rastgele gurultu (karincalanma)
    "fpn_col": (2.2e-5, 5.4e-5),     # lu: sabit sutun deseni
    "fpn_row": (0.0, 2.0e-5),        # sabit satir deseni
    "base_sigma": (20, 40),          # yerel ton esleme: taban olcegi (320 pikselde)
    "base_open": 12,                 # tabandan dislanan kucuk sicak nesne yaricapi (320 pikselde)
    "base_alpha": (0.01, 0.40),      # lu: taban (gokyuzu-zemin farki) ne kadar kalsin
    "snr": (21, 63),                 # lu: detay tavani / gurultu (hedef ne kadar belirgin)
    "agc_clip": (0.2, 0.7),          # AGC: iki uctan kirpilan yuzde
    "agc_plateau": (3, 90),          # lu: histogram esitleme tavani (ortalama kutunun kati)
    "agc_linear": (0.43, 0.63),      # dogrusal germe karisim orani
    "out_max": 251,                  # gercek kamerada en parlak deger ~251
    "jpeg_prob": 0.5,
    "jpeg_q": (45, 85),
}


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


def _name_seed(fname):
    return int(hashlib.md5(fname.encode("utf-8")).hexdigest()[:8], 16) + SEED


def _lu(rng, ab):
    a, b = ab
    return float(np.exp(rng.uniform(np.log(a), np.log(b))))


def _srgb_to_lin(a):
    a = a / 255.0
    return np.where(a <= 0.04045, a / 12.92, ((a + 0.055) / 1.055) ** 2.4)


def _box_blur(a, r):
    if r < 1:
        return a
    k = 2 * r + 1
    p = np.pad(a, r, mode="edge")
    c = np.pad(p.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    return (c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]) / (k * k)


def _gauss(a, sigma):
    """Uc kez kutu filtresi ~ Gauss bulaniklik."""
    if sigma <= 0.3:
        return a
    r = max(1, int(round(np.sqrt(12 * sigma ** 2 / 3 + 1) / 2 - 0.5)))
    for _ in range(3):
        a = _box_blur(a, r)
    return a


def _shift_op(a, r, axis, op):
    p = np.pad(a, [(r, r) if i == axis else (0, 0) for i in range(2)], mode="edge")
    n = a.shape[axis]
    out = np.take(p, range(0, n), axis=axis)
    for k in range(1, 2 * r + 1):
        out = op(out, np.take(p, range(k, k + n), axis=axis))
    return out


def _opening(a, r):
    """Morfolojik acma: r'den kucuk parlak nesneleri (drone, kus) siler, buyuk alanlari korur."""
    if r < 1:
        return a
    e = _shift_op(_shift_op(a, r, 0, np.minimum), r, 1, np.minimum)
    return _shift_op(_shift_op(e, r, 0, np.maximum), r, 1, np.maximum)


def _resize(a, size, method):
    return np.asarray(Image.fromarray(a.astype(np.float32), mode="F").resize(size, method),
                      dtype=np.float64)


def _agc(raw, rng):
    """Iki uctan kirp + germe, tavanli histogram esitleme ile karistir. 0-1 dondurur."""
    S = SENSOR
    c = rng.uniform(*S["agc_clip"])
    lo, hi = np.percentile(raw, [c, 100 - c])
    x = np.clip((raw - lo) / max(hi - lo, 1e-12), 0.0, 1.0)
    bins = 512
    hist, _ = np.histogram(x, bins=bins, range=(0.0, 1.0))
    cap = max(1.0, _lu(rng, S["agc_plateau"]) * x.size / bins)
    hist = np.minimum(hist, cap).astype(np.float64)
    cdf = np.cumsum(hist)
    cdf = (cdf - cdf[0]) / max(cdf[-1] - cdf[0], 1e-12)
    he = cdf[np.minimum((x * bins).astype(int), bins - 1)]
    m = rng.uniform(*S["agc_linear"])
    return m * x + (1 - m) * he


def sensor_thermal(img: Image.Image, fname: str) -> Image.Image:
    """Termal sensor modeli. Rastgelelik sadece dosya adindan turetilen uretecten
    (global random'a dokunmaz; ikiz setlerde ayni adli goruntu ayni ayarlari alir)."""
    S = SENSOR
    rng = np.random.default_rng(_name_seed(fname))
    g = np.asarray(img.convert("L"), dtype=np.float64)
    H, W = g.shape
    raw = _srgb_to_lin(g)

    # 1) sicaklik dengesi: cok sicak parcalari bastir, gokyuzune ufka dogru egim ver
    knee = rng.uniform(*S["hot_knee"])
    raw = np.where(raw > knee, knee + (raw - knee) * rng.uniform(*S["hot_gain"]), raw)
    raw = raw + np.linspace(0.0, 1.0, H)[:, None] * _lu(rng, S["sky_grad"])

    # 2) optik bulaniklik + sensor cozunurlugu (piksel alani ortalamasi)
    raw = _gauss(raw, rng.uniform(*S["blur"]))
    s = int(rng.integers(S["res"][0], S["res"][1] + 1))
    raw = _resize(raw, (s, s), Image.BOX)

    # 3) gurultu + sabit desen (tek kanal)
    nz = _lu(rng, S["noise"])
    raw = raw + rng.normal(0.0, nz, raw.shape)
    raw = raw + rng.normal(0.0, _lu(rng, S["fpn_col"]), s)[None, :]
    raw = raw + rng.normal(0.0, rng.uniform(*S["fpn_row"]), s)[:, None]

    # 4) yerel ton esleme (termal kameralardaki detay vurgusu): taban bastirilir, detay
    #    korunur ama tavanlanir -> gokyuzu orta gri, parlak kenarin ustunde koyu hale
    r_open = max(1, int(round(S["base_open"] * s / 320)))
    base = _gauss(_opening(raw, r_open), rng.uniform(*S["base_sigma"]) * s / 320)  # kucuk sicak nesne tabana girmez -> etrafinda koyu hale olusmaz
    det = raw - base
    d0 = nz * _lu(rng, S["snr"])
    det = det / (1.0 + np.abs(det) / d0)
    raw = _lu(rng, S["base_alpha"]) * base + det

    # 5) AGC -> 0..out_max, tekrar 640'a buyut, JPEG
    x = _agc(raw, rng) * S["out_max"]
    x = _resize(x, (W, H), Image.BILINEAR)
    gray = Image.fromarray(np.clip(x, 0, 255).round().astype(np.uint8), mode="L")
    res = Image.merge("RGB", (gray, gray, gray))
    if rng.random() < S["jpeg_prob"]:
        buf = io.BytesIO()
        res.save(buf, "JPEG", quality=int(rng.integers(S["jpeg_q"][0], S["jpeg_q"][1] + 1)))
        buf.seek(0)
        res = Image.open(buf).convert("RGB")
    return res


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
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="outputs_merged_v5b", help="images/ + labels/ iceren temiz render klasoru")
    ap.add_argument("--dst", default="outputs_v5b", help="cikti klasoru")
    ap.add_argument("--sensor", action="store_true",
                    help="termal goruntulere eski efektler yerine sensor modeli uygula")
    args = ap.parse_args()
    src = args.src if os.path.isabs(args.src) else os.path.join(BASE, args.src)
    dst = args.dst if os.path.isabs(args.dst) else os.path.join(BASE, args.dst)
    src_img, src_lbl = os.path.join(src, "images"), os.path.join(src, "labels")
    dst_img, dst_lbl = os.path.join(dst, "images"), os.path.join(dst, "labels")

    if os.path.normpath(src) == os.path.normpath(dst):
        raise SystemExit("DUR: --src ve --dst ayni klasor olamaz.")

    random.seed(SEED)
    np.random.seed(SEED)

    os.makedirs(dst_img, exist_ok=True)
    os.makedirs(dst_lbl, exist_ok=True)

    images = sorted(f for f in os.listdir(src_img) if f.lower().endswith(".png"))
    if not images:
        print(f"Goruntu bulunamadi: {src_img}")
        return

    n_thermal = 0
    for i, fname in enumerate(images, 1):
        img = Image.open(os.path.join(src_img, fname)).convert("RGB")
        is_thermal = "thermal" in fname.lower()
        n_thermal += is_thermal
        if args.sensor and is_thermal:
            out = sensor_thermal(img, fname)     # global random'a DOKUNMAZ -> RGB'ler ayni kalir
        else:
            out = augment(img, is_thermal)
        out.save(os.path.join(dst_img, fname))

        base = os.path.splitext(fname)[0] + ".txt"
        lbl = os.path.join(src_lbl, base)
        if os.path.exists(lbl):
            shutil.copy(lbl, os.path.join(dst_lbl, base))

        if i % 200 == 0 or i == len(images):
            print(f"  {i}/{len(images)}")

    print(f"Bitti -> {dst_img}")
    mode = "SENSOR MODELI" if args.sensor else "blur+gurultu+JPEG, hava efekti YOK"
    print(f"  toplam: {len(images)}  termal ({mode}): {n_thermal}")


if __name__ == "__main__":
    main()