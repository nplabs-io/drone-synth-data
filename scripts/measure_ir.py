"""
measure_ir.py
=============
Termal (IR) goruntulerin "sensor gorunumunu" sayiyla olcer. Gercek kareler ile
render'lari ayni olculerle kiyaslamak icin. Blender'a GEREK YOK:
    pip install numpy pillow

Kullanim (proje kokunden):
    python scripts\\measure_ir.py --src real_data\\svanstrom_ir\\finetune_pool --name gercek
    python scripts\\measure_ir.py --src outputs_v5b --filter thermal --name v5b
    python scripts\\measure_ir.py --src outputs_v6_base --name v6
    python scripts\\measure_ir.py --src outputs_v6_base_sensor --name v6s --resize 320

KURAL: Svanstrom TEST bolumu verilirse calismaz (gozle sizinti yasagi).

Olculer (her goruntu icin, 0-255 gri seviye):
  sky_med   : ust bandin (yukseklik %0-25) ortanca parlakligi  -> gokyuzu grisi
  gnd_med   : alt bandin (%80-100) ortanca parlakligi           -> zemin grisi
  noise     : ust bantta, yumusak arka plan cikarilinca kalan titresimin
              saglam standart sapmasi (1.4826 x MAD)            -> karincalanma
  fpn_ratio : ust banttaki sutun ortalamalarinin sapmasi / sadece rastgele
              gurultuden beklenen sapma. ~1 desen yok, >=2 belirgin cizgi -> izgara
  p1, p99   : en karanlik %1 ve en parlak %1 esigi              -> kullanilan aralik
  sat_hi, sat_lo : tam 255 / tam 0 piksel orani
  tgt_con   : (etiketli karede) kutunun en parlak %10'u - cevresinin ortancasi

Cikti (outputs\\olcum\\):
  <name>_per_image.csv   her goruntu
  <name>_summary.txt     her olcu icin %5 / %50 / %95 (drone'lu ve bos ayri)
  <name>_sheet.png       rastgele 24 goruntu yan yana (gozle kiyas)
"""

import argparse
import csv
import os
import random
import sys

import numpy as np
from PIL import Image

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(BASE, "outputs", "olcum")
METRICS = ["sky_med", "gnd_med", "noise", "fpn_ratio", "p1", "p99",
           "sat_hi", "sat_lo", "tgt_con"]


def box_blur(a, r=2):
    """(2r+1)x(2r+1) ortalama filtresi (kenarlar tekrarlanir)."""
    k = 2 * r + 1
    p = np.pad(a, r, mode="edge")
    c = np.pad(p.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    s = c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]
    return s / (k * k)


def robust_std(x):
    x = x[np.isfinite(x)]
    if x.size < 20:
        return float("nan")
    return float(1.4826 * np.median(np.abs(x - np.median(x))))


def read_boxes(lbl_path, W, H):
    boxes = []
    if os.path.exists(lbl_path):
        with open(lbl_path) as f:
            for ln in f:
                p = ln.split()
                if len(p) >= 5:
                    xc, yc, w, h = (float(v) for v in p[1:5])
                    boxes.append((int((xc - w / 2) * W), int((yc - h / 2) * H),
                                  int(np.ceil((xc + w / 2) * W)), int(np.ceil((yc + h / 2) * H))))
    return boxes


def measure(img_path, lbl_path, resize=0):
    im = Image.open(img_path).convert("L")
    if resize and im.width != resize:            # 640'lik render'i gercek kamera boyuna getir
        im = im.resize((resize, round(im.height * resize / im.width)), Image.BOX)
    g = np.asarray(im, dtype=np.float64)
    H, W = g.shape
    boxes = read_boxes(lbl_path, W, H)

    mask = np.ones_like(g, dtype=bool)            # True = olcume dahil
    for x0, y0, x1, y1 in boxes:                  # hedefi (pay birakarak) disla
        pw, ph = max(4, x1 - x0), max(4, y1 - y0)
        mask[max(0, y0 - ph):min(H, y1 + ph), max(0, x0 - pw):min(W, x1 + pw)] = False

    top = slice(0, max(8, int(H * 0.25)))
    bot = slice(int(H * 0.80), H)
    resid = g - box_blur(g, 2)

    top_vals = g[top][mask[top]]
    top_res = resid[top].copy()
    top_res[~mask[top]] = np.nan
    noise = robust_std(top_res.ravel())

    col_means = np.nanmean(top_res, axis=0)
    n_rows = np.sum(np.isfinite(top_res), axis=0).clip(min=1)
    expected = noise / np.sqrt(np.median(n_rows)) if noise and noise > 0 else float("nan")
    col_std = float(np.nanstd(col_means))
    fpn_ratio = col_std / expected if expected and expected > 1e-6 else float("nan")

    tgt = float("nan")
    if boxes:
        x0, y0, x1, y1 = boxes[0]
        x0, y0 = max(0, x0), max(0, y0)
        x1, y1 = min(W, max(x1, x0 + 1)), min(H, max(y1, y0 + 1))
        inner = g[y0:y1, x0:x1]
        pw, ph = max(3, x1 - x0), max(3, y1 - y0)
        ring = g[max(0, y0 - ph):min(H, y1 + ph), max(0, x0 - pw):min(W, x1 + pw)].copy()
        ring_mask = np.ones_like(ring, dtype=bool)
        ry0, rx0 = y0 - max(0, y0 - ph), x0 - max(0, x0 - pw)
        ring_mask[ry0:ry0 + (y1 - y0), rx0:rx0 + (x1 - x0)] = False
        if inner.size and ring_mask.any():
            tgt = float(np.percentile(inner, 90) - np.median(ring[ring_mask]))

    return {
        "sky_med": float(np.median(top_vals)) if top_vals.size else float("nan"),
        "gnd_med": float(np.median(g[bot])),
        "noise": noise,
        "fpn_ratio": fpn_ratio,
        "p1": float(np.percentile(g, 1)),
        "p99": float(np.percentile(g, 99)),
        "sat_hi": float(np.mean(g >= 255)),
        "sat_lo": float(np.mean(g <= 0)),
        "tgt_con": tgt,
        "has_box": int(bool(boxes)),
        "size": f"{W}x{H}",
    }


def contact_sheet(paths, out_path, cols=6, rows=4, tw=320, th=256):
    sheet = Image.new("L", (cols * tw, rows * th), 0)
    for k, p in enumerate(paths[:cols * rows]):
        im = Image.open(p).convert("L").resize((tw, th))
        sheet.paste(im, ((k % cols) * tw, (k // cols) * th))
    sheet.save(out_path)


def pct(vals, q):
    v = np.array([x for x in vals if np.isfinite(x)])
    return f"{np.percentile(v, q):8.3f}" if v.size else "     nan"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="images/ (ve varsa labels/) iceren klasor")
    ap.add_argument("--name", required=True, help="cikti dosyalarinin on eki")
    ap.add_argument("--filter", default="", help="sadece adinda bu metin gecen dosyalar")
    ap.add_argument("--max", type=int, default=600, help="en fazla kac goruntu (rastgele)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resize", type=int, default=0,
                    help="olcmeden once genisligi bu piksele getir (gercekle adil kiyas icin 320)")
    args = ap.parse_args()

    src = args.src if os.path.isabs(args.src) else os.path.join(BASE, args.src)
    norm = os.path.normpath(src).lower().replace("/", "\\")
    if "svanstrom_ir" in norm and "\\test" in norm:
        sys.exit("DUR: Svanstrom TEST bolumu olculmez (gozle sizinti). finetune_pool kullan.")

    img_dir, lbl_dir = os.path.join(src, "images"), os.path.join(src, "labels")
    if not os.path.isdir(img_dir):
        sys.exit(f"Klasor yok: {img_dir}")
    files = sorted(f for f in os.listdir(img_dir)
                   if f.lower().endswith((".png", ".jpg")) and args.filter in f)
    if not files:
        sys.exit("Uygun goruntu bulunamadi (filtreyi kontrol et).")
    random.Random(args.seed).shuffle(files)
    files = files[:args.max]

    os.makedirs(OUT, exist_ok=True)
    rows = []
    for i, f in enumerate(files, 1):
        lbl = os.path.join(lbl_dir, os.path.splitext(f)[0] + ".txt")
        r = measure(os.path.join(img_dir, f), lbl, args.resize)
        r["file"] = f
        rows.append(r)
        if i % 100 == 0 or i == len(files):
            print(f"  {i}/{len(files)}")

    with open(os.path.join(OUT, f"{args.name}_per_image.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["file", "size", "has_box"] + METRICS)
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})

    lines = [f"OLCUM: {args.name}   kaynak: {src}   filtre: '{args.filter}'",
             f"goruntu: {len(rows)}  (drone'lu {sum(r['has_box'] for r in rows)}, "
             f"bos {sum(1 - r['has_box'] for r in rows)})   boyut: "
             f"{sorted({r['size'] for r in rows})}", ""]
    for group, sel in (("TUMU", rows),
                       ("DRONE'LU", [r for r in rows if r["has_box"]]),
                       ("BOS", [r for r in rows if not r["has_box"]])):
        if not sel:
            continue
        lines.append(f"[{group}]  {'olcu':<10} {'%5':>8} {'%50':>8} {'%95':>8}")
        for m in METRICS:
            vals = [r[m] for r in sel]
            lines.append(f"           {m:<10} {pct(vals, 5)} {pct(vals, 50)} {pct(vals, 95)}")
        lines.append("")
    summary = "\n".join(lines)
    print("\n" + summary)
    with open(os.path.join(OUT, f"{args.name}_summary.txt"), "w", encoding="utf-8") as fh:
        fh.write(summary + "\n")

    contact_sheet([os.path.join(img_dir, f) for f in files], os.path.join(OUT, f"{args.name}_sheet.png"))
    print(f"Kaydedildi: {OUT}\\{args.name}_summary.txt / _per_image.csv / _sheet.png")


if __name__ == "__main__":
    main()