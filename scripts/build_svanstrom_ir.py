"""
build_svanstrom_ir.py
=====================
Svanstrom (Halmstad) Drone Detection Dataset'in KIZILOTESI (IR) videolarindan
YOLO formatinda gercek termal TEST seti + INCE AYAR HAVUZU uretir.

Blender'a GEREK YOK. Gerekenler:
    pip install mcos-decoder opencv-python pandas openpyxl pillow

audit_leakage.py ayni klasorde (scripts\\) olmali; benzerlik olcusu oradan alinir.

Kullanim (proje kokunden):
    python scripts\\build_svanstrom_ir.py --src real_data\\raw\\Drone-detection-dataset\\Data

Ne yapar:
1. Video_dataset_description.xlsx'ten her IR videonun sinifini, mesafe grubunu
   (CLOSE/MEDIUM/DISTANT) ve drone tipini okur.
2. Etiketleri (.mat, MATLAB groundTruth nesnesi) mcos-decoder ile okur.
3. Guvenilmez videolari DISARIDA birakir (sebebiyle excluded.csv'ye yazar):
   - Iki drone'lu videolar: decoder kare basina sadece 1 kutu dondurur,
     ikinci drone etiketsiz kalir, model onu bulunca haksiz yanlis alarm sayilir.
   - Drone videolarinda etiket sayisi ile kare sayisi 1'den fazla farkliysa
     (kutular yanlis karelere kayar).
4. Her videodan her STRIDE'inci kareyi alir (varsayilan 30 = saniyede 1 kare).
5. Drone karesi: sinif 0 kutusu. Drone videosunda kutusu olmayan kare ATLANIR
   (drone kadrajda mi degil mi bilinmez). Kus/ucak/helikopter: bos etiket (negatif).
6. CEKIM GRUBU bulur: iki videonun herhangi iki karesi neredeyse ayniysa
   (dhash Hamming <= 5, audit_leakage.py ile ayni olcu) ayni gruba girer
   (sinif farketmez). Ayni gun/ayni yerde cekilmis videolar boylece birlesir.
7. Gruplari bolmeden dagitir: her drone tipi iki bolumde de olacak sekilde
   drone karelerinin ~%30'u ince ayar havuzuna, gerisi teste. Negatiflerin de
   ~%30'u havuza. Seed sabit. BU BOLME BIR KEZ YAPILIR, BIR DAHA DEGISMEZ.

Cikti (real_data\\svanstrom_ir\\):
    test\\images, test\\labels
    finetune_pool\\images, finetune_pool\\labels
    meta.csv          -> her kare: dosya, sinif, video, grup, mesafe, drone tipi, bolum, kutu boyu
    excluded.csv      -> disarida birakilan videolar ve sebebi
    split_report.txt  -> ozet
"""

import argparse
import csv
import itertools
import os
import random
import shutil
from collections import Counter, defaultdict

import cv2
import pandas as pd
from mcos_decoder import load_groundtruth

from audit_leakage import NEAR_DUP, dhash, ham

SEED = 42
STRIDE = 30             # 30 fps videoda saniyede 1 kare
FINETUNE_FRAC = 0.30    # drone (ve ayrica negatif) karelerinin havuza giden hedef orani
MATLAB_OFFSET = 0.5     # MATLAB'da ilk pikselin merkezi 1, sol kenari 0.5 -> 0-tabanli kenara cevir

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_OUT = os.path.join(BASE, "real_data", "svanstrom_ir")


def read_meta(src):
    df = pd.read_excel(os.path.join(src, "Video_dataset_description.xlsx"))
    df.columns = ["sensor", "cls", "num", "dist", "binnum", "drone_type"]
    df = df[df["sensor"].astype(str).str.strip() == "IR"]
    meta = {}
    for _, r in df.iterrows():
        cls = str(r["cls"]).strip()
        stem = f"IR_{cls}_{int(r['num']):03d}"
        dt = "" if pd.isna(r["drone_type"]) else str(r["drone_type"]).strip()
        meta[stem] = {"cls": cls, "num": int(r["num"]),
                      "dist": str(r["dist"]).strip(), "drone_type": dt}
    return meta


def read_frames(path, stride):
    """Videoyu bastan sona okur; toplam kare sayisi + sadece ornek kareleri dondurur."""
    cap = cv2.VideoCapture(path)
    kept, n = {}, 0
    while True:
        ok, img = cap.read()
        if not ok:
            break
        if n % stride == 0:
            kept[n] = img
        n += 1
    cap.release()
    return n, kept


def to_yolo(b, W, H):
    x, y, w, h = b
    x0 = max(0.0, x - MATLAB_OFFSET)
    y0 = max(0.0, y - MATLAB_OFFSET)
    x1 = min(float(W), x0 + w)
    y1 = min(float(H), y0 + h)
    if x1 <= x0 or y1 <= y0:
        return None
    return ((x0 + x1) / 2 / W, (y0 + y1) / 2 / H, (x1 - x0) / W, (y1 - y0) / H)


def find_groups(hashes):
    """hashes: {video: [dhash,...]}. Herhangi iki karesi Hamming<=NEAR_DUP olan videolari birlestirir."""
    vids = sorted(hashes)
    parent = {v: v for v in vids}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in itertools.combinations(vids, 2):
        if find(a) == find(b):
            continue
        if min(ham(x, y) for x in hashes[a] for y in hashes[b]) <= NEAR_DUP:
            parent[find(a)] = find(b)
    roots = sorted({find(v) for v in vids})
    gid = {r: i for i, r in enumerate(roots)}
    return {v: gid[find(v)] for v in vids}


def assign_splits(rows, group_of):
    """Gruplari bolmeden test / finetune_pool'a dagitir.

    Drone iceren gruplar az oldugu icin (Svanstrom IR'de 6) tum kombinasyonlar
    denenir. Kural: her drone tipi IKI bolumde de bulunmali; bunu saglayanlar
    arasinda drone karelerinin %30'una en yakin olan secilir.
    Sadece negatif iceren gruplar karistirilir, negatif karelerin ~%30'u havuza.
    """
    drone_frames, types = Counter(), defaultdict(set)
    neg_frames = Counter()
    for r in rows:
        g = group_of[r["video"]]
        if r["cls"] == "DRONE":
            drone_frames[g] += 1
            types[g].add(r["drone_type"])
        else:
            neg_frames[g] += 1
    dgroups = sorted(drone_frames)
    all_types = set().union(*types.values())
    total = sum(drone_frames.values())
    if len(dgroups) > 16:
        raise SystemExit(f"{len(dgroups)} drone grubu var, tum kombinasyon denemesi cok uzun.")

    best = None
    for k in range(1, len(dgroups)):
        for ft in itertools.combinations(dgroups, k):
            rest = [g for g in dgroups if g not in ft]
            ft_types = set().union(*(types[g] for g in ft))
            rest_types = set().union(*(types[g] for g in rest))
            ok = ft_types == all_types and rest_types == all_types
            frac = sum(drone_frames[g] for g in ft) / total
            key = (not ok, abs(frac - FINETUNE_FRAC), ft)
            if best is None or key < best[0]:
                best = (key, set(ft), frac, ok)
    _, ft_set, frac, ok = best
    if not ok:
        print("UYARI: her drone tipini iki bolume de koyan bir dagilim yok.")
    print(f"Drone gruplari: {len(dgroups)}  havuza giden: {sorted(ft_set)}  "
          f"(drone karelerinin %{frac*100:.0f}'i)")

    neg_only = sorted(g for g in set(group_of.values()) if g not in drone_frames)
    random.Random(SEED).shuffle(neg_only)
    neg_total = sum(neg_frames.values())
    neg_ft = sum(neg_frames[g] for g in ft_set)
    for g in neg_only:
        if neg_ft >= FINETUNE_FRAC * neg_total:
            break
        ft_set.add(g)
        neg_ft += neg_frames[g]
    return {g: ("finetune_pool" if g in ft_set else "test") for g in set(group_of.values())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="Drone-detection-dataset\\Data klasoru")
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--stride", type=int, default=STRIDE)
    args = ap.parse_args()

    ir_dir = os.path.join(args.src, "Video_IR")
    meta = read_meta(args.src)
    if os.path.isdir(args.out):
        shutil.rmtree(args.out)          # temiz basla
    stage = os.path.join(args.out, "_all")
    os.makedirs(os.path.join(stage, "images"))
    os.makedirs(os.path.join(stage, "labels"))

    # --- 1) kareleri cikar, etiketle ---
    excluded, rows = [], []
    stems = sorted(meta)
    for i, stem in enumerate(stems, 1):
        m = meta[stem]
        mp4 = os.path.join(ir_dir, stem + ".mp4")
        mat = os.path.join(ir_dir, stem + "_LABELS.mat")
        is_drone = m["cls"] == "DRONE"
        if not (os.path.exists(mp4) and os.path.exists(mat)):
            excluded.append((stem, "dosya eksik"))
            continue
        if is_drone and ("," in m["drone_type"] or " and " in m["drone_type"]):
            excluded.append((stem, f"iki drone: {m['drone_type']}"))
            continue

        n_frames, kept = read_frames(mp4, args.stride)
        bboxes = load_groundtruth(mat) if is_drone else None
        if is_drone and abs(len(bboxes) - n_frames) > 1:
            excluded.append((stem, f"etiket {len(bboxes)} != kare {n_frames}"))
            continue

        for fi, img in sorted(kept.items()):
            H, W = img.shape[:2]
            if is_drone:
                if fi >= len(bboxes) or bboxes[fi] is None:
                    continue
                yb = to_yolo(bboxes[fi], W, H)
                if yb is None:
                    continue
                line = f"0 {yb[0]:.6f} {yb[1]:.6f} {yb[2]:.6f} {yb[3]:.6f}\n"
                box_px = max(yb[2] * W, yb[3] * H)
            else:
                line, box_px = "", 0.0
            name = f"svIR_{m['cls'].lower()}_{m['num']:03d}_f{fi:04d}"
            cv2.imwrite(os.path.join(stage, "images", name + ".png"), img)
            with open(os.path.join(stage, "labels", name + ".txt"), "w") as f:
                f.write(line)
            rows.append({"file": name, "cls": m["cls"], "video": stem,
                         "dist": m["dist"], "drone_type": m["drone_type"],
                         "box_px": round(box_px, 1)})
        if i % 50 == 0 or i == len(stems):
            print(f"  kare cikarma: {i}/{len(stems)} video")

    # --- 2) cekim gruplari ---
    print("Cekim gruplari araniyor (birkac dakika surebilir)...")
    hashes = defaultdict(list)
    for r in rows:
        hashes[r["video"]].append(dhash(os.path.join(stage, "images", r["file"] + ".png")))
    group_of = find_groups(hashes)
    split_of_group = assign_splits(rows, group_of)

    # --- 3) dosyalari bolumlere tasi ---
    for part in ("test", "finetune_pool"):
        os.makedirs(os.path.join(args.out, part, "images"))
        os.makedirs(os.path.join(args.out, part, "labels"))
    for r in rows:
        r["group"] = group_of[r["video"]]
        r["split"] = split_of_group[r["group"]]
        for sub, ext in (("images", ".png"), ("labels", ".txt")):
            shutil.move(os.path.join(stage, sub, r["file"] + ext),
                        os.path.join(args.out, r["split"], sub, r["file"] + ext))
    shutil.rmtree(stage)

    # --- 4) kayitlar ---
    with open(os.path.join(args.out, "meta.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["file", "cls", "video", "group", "dist",
                                          "drone_type", "split", "box_px"])
        w.writeheader()
        for r in rows:
            w.writerow({**r, "file": r["file"] + ".png"})
    with open(os.path.join(args.out, "excluded.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["video", "sebep"])
        w.writerows(excluded)

    n_groups = len(set(group_of.values()))
    sizes = sorted(Counter(group_of.values()).values(), reverse=True)
    lines = ["=" * 60, "SVANSTROM IR -> YOLO", "=" * 60,
             f"stride: {args.stride}  seed: {SEED}  finetune hedefi: %{FINETUNE_FRAC*100:.0f} (drone karesi)",
             f"disarida birakilan video: {len(excluded)} (bkz. excluded.csv)",
             f"cekim grubu: {n_groups}  en buyuk 5 grup (video): {sizes[:5]}", ""]
    for part in ("test", "finetune_pool"):
        pr = [r for r in rows if r["split"] == part]
        lines.append(f"[{part}] {len(pr)} kare, {len({r['video'] for r in pr})} video, "
                     f"{len({r['group'] for r in pr})} grup")
        lines.append(f"  sinif (kare): {dict(Counter(r['cls'] for r in pr))}")
        dr = [r for r in pr if r["cls"] == "DRONE"]
        lines.append(f"  drone mesafe (kare): {dict(Counter(r['dist'] for r in dr))}")
        lines.append(f"  drone tipi (kare): {dict(Counter(r['drone_type'] for r in dr))}")
        if dr:
            px = sorted(r["box_px"] for r in dr)
            lines.append(f"  drone kutu boyu (px, uzun kenar, 320x256'da): "
                         f"min {px[0]}  medyan {px[len(px)//2]}  max {px[-1]}")
        lines.append("")
    report = "\n".join(lines)
    print("\n" + report)
    with open(os.path.join(args.out, "split_report.txt"), "w", encoding="utf-8") as f:
        f.write(report + "\n")


if __name__ == "__main__":
    main()
