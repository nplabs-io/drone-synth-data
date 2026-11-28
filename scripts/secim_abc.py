"""
secim_abc.py — Sohbet 3 (A/B/C) icin gercek goruntu secimi
============================================================
finetune_pool'dan (testten tamamen ayri gercek havuz) sabit seed'le secim yapar.
Ultralytics gerekmez; meta.csv ve dosyalari okur, hard link ile klasor kurar.

    py -3.10 scripts\\secim_abc.py

Ne yapar:
1. IZLEME SETI ayirir: havuzdaki videolarin ~%15'i (her drone oturumundan ve her
   negatif siniftan en az 1 video, video basina en fazla 4 kare). Bu set egitimde
   KULLANILMAZ, sadece egitim egrilerini izlemek icin. Model secmede de kullanilmaz.
2. Kalan videolardan bir SIRA olusturur:
   - Drone: 3 cekim oturumu sirayla; once her videodan 1 kare, sonra 2. kare...
   - Negatif: kus / ucak / helikopter sirayla; ayni sekilde video video.
   Boylece secilen kareler mumkun oldugunca FARKLI videolardan gelir (ayni videonun
   1 sn arayla kareleri neredeyse aynidir, tek ornek sayilir).
3. N=100 -> siradan ilk 50 drone + ilk 50 negatif. N=200 -> ilk 100 + ilk 100.
   100'luk set 200'luk setin ICINDEDIR (ic ice).
4. Kayit: outputs\\abc\\n100, n200, izleme (images/ + labels/, hard link)
         outputs\\abc\\secim_listesi.csv, secim_raporu.txt

Secim bir kez yapilir. Klasor varsa DURUR (--force ile ayni seed'le bastan kurar;
sonuc birebir ayni cikar).
"""

import argparse
import csv
import os
import random
import shutil
import sys
from collections import Counter, defaultdict

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(BASE, "real_data", "svanstrom_ir")
POOL = os.path.join(DATA, "finetune_pool")
OUT = os.path.join(BASE, "outputs", "abc")

SEED = 2026
N_LIST = (100, 200)
IZLEME_FRAC = 0.15
IZLEME_MAX_PER_VIDEO = 4
NEG_CLASSES = ("BIRD", "AIRPLANE", "HELICOPTER")


def link_or_copy(src, dst):
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def read_meta():
    path = os.path.join(DATA, "meta.csv")
    if not os.path.exists(path):
        sys.exit(f"meta.csv yok: {path}")
    with open(path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    pool = [r for r in rows if r["split"] == "finetune_pool"]
    test_files = {r["file"] for r in rows if r["split"] == "test"}
    if not pool:
        sys.exit("meta.csv'de finetune_pool karesi yok.")
    for r in pool:
        if r["file"] in test_files:
            sys.exit(f"DUR: {r['file']} hem test hem havuzda gorunuyor.")
        for sub, ext in (("images", ""), ("labels", ".txt")):
            name = r["file"] if sub == "images" else os.path.splitext(r["file"])[0] + ext
            if not os.path.exists(os.path.join(POOL, sub, name)):
                sys.exit(f"DUR: havuzda dosya eksik: {sub}\\{name}")
    return pool


def interleave(buckets, vids, rng):
    """buckets: {anahtar: [video,...]}. Tur tur: her turda her videodan 1 kare,
    anahtarlar (oturum ya da sinif) sirayla. Donus: kare (dosya) sirasi."""
    per_key = {}
    for k in sorted(buckets):
        vl = sorted(buckets[k])
        rng.shuffle(vl)
        lists = []
        for v in vl:
            fr = sorted(vids[v]["frames"])
            rng.shuffle(fr)
            lists.append(fr)
        per_key[k] = lists
    order, p = [], 0
    while True:
        layer = {k: [fl[p] for fl in per_key[k] if p < len(fl)] for k in per_key}
        if not any(layer.values()):
            break
        while any(layer.values()):
            for k in sorted(layer):
                if layer[k]:
                    order.append(layer[k].pop(0))
        p += 1
    return order


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="var olan secimi silip ayni seed'le bastan kur")
    args = ap.parse_args()

    if os.path.isdir(OUT) and os.path.exists(os.path.join(OUT, "secim_listesi.csv")):
        if not args.force:
            sys.exit(f"Secim zaten yapilmis: {OUT}\nDegistirmiyoruz. Bastan kurmak icin --force.")
        for sub in ("n100", "n200", "izleme"):
            shutil.rmtree(os.path.join(OUT, sub), ignore_errors=True)

    pool = read_meta()
    meta = {r["file"]: r for r in pool}
    vids = {}
    for r in pool:
        v = vids.setdefault(r["video"], {"cls": r["cls"], "group": r["group"], "frames": []})
        v["frames"].append(r["file"])

    rng = random.Random(SEED)

    # --- 1) izleme seti: video duzeyinde ayrilir ---
    izleme_vids = set()
    drone_by_group = defaultdict(list)
    neg_by_class = defaultdict(list)
    for v, info in vids.items():
        if info["cls"] == "DRONE":
            drone_by_group[info["group"]].append(v)
        else:
            neg_by_class[info["cls"]].append(v)
    for buckets in (drone_by_group, neg_by_class):
        for k in sorted(buckets):
            vl = sorted(buckets[k])
            rng.shuffle(vl)
            n_res = max(1, round(len(vl) * IZLEME_FRAC)) if len(vl) >= 3 else 0
            izleme_vids.update(vl[:n_res])
    izleme = []
    for v in sorted(izleme_vids):
        fr = sorted(vids[v]["frames"])
        rng.shuffle(fr)
        izleme += sorted(fr[:IZLEME_MAX_PER_VIDEO])

    # --- 2) kalan videolardan sira ---
    d_buckets = {g: [v for v in vl if v not in izleme_vids] for g, vl in drone_by_group.items()}
    n_buckets = {c: [v for v in vl if v not in izleme_vids] for c, vl in neg_by_class.items()}
    d_order = interleave(d_buckets, vids, rng)
    n_order = interleave(n_buckets, vids, rng)

    sets = {}
    for n in N_LIST:
        nd, nn = n // 2, n - n // 2
        if len(d_order) < nd or len(n_order) < nn:
            sys.exit(f"DUR: N={n} icin yeterli kare yok (drone {len(d_order)}, negatif {len(n_order)}).")
        sets[f"n{n}"] = d_order[:nd] + n_order[:nn]
    sets["izleme"] = izleme

    # --- 3) kontroller ---
    biggest = f"n{max(N_LIST)}"
    used_vids = {meta[f]["video"] for f in sets[biggest]}
    if used_vids & izleme_vids:
        sys.exit("DUR: izleme videosu egitim secimine karisti (olmamali).")
    if not set(sets[f"n{min(N_LIST)}"]) <= set(sets[biggest]):
        sys.exit("DUR: kucuk set buyuk setin icinde degil (olmamali).")

    # --- 4) klasorler (hard link) ---
    for role, files in sets.items():
        img_out = os.path.join(OUT, role, "images")
        lbl_out = os.path.join(OUT, role, "labels")
        os.makedirs(img_out)
        os.makedirs(lbl_out)
        for f in files:
            stem = os.path.splitext(f)[0]
            link_or_copy(os.path.join(POOL, "images", f), os.path.join(img_out, f))
            link_or_copy(os.path.join(POOL, "labels", stem + ".txt"), os.path.join(lbl_out, stem + ".txt"))

    with open(os.path.join(OUT, "secim_listesi.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        roles = list(sets)
        w.writerow(["file", "cls", "video", "group", "dist"] + roles)
        all_files = sorted(set().union(*sets.values()))
        member = {r: set(fl) for r, fl in sets.items()}
        for f in all_files:
            m = meta[f]
            w.writerow([f, m["cls"], m["video"], m["group"], m["dist"]] + [int(f in member[r]) for r in roles])

    # --- 5) rapor ---
    lines = ["=" * 60, "SECIM RAPORU (Sohbet 3, A/B/C)", "=" * 60,
             f"seed {SEED}  havuz: {len(pool)} kare, {len(vids)} video",
             f"izleme icin ayrilan video: {len(izleme_vids)}", ""]
    for role, files in sets.items():
        rows = [meta[f] for f in files]
        dr = [r for r in rows if r["cls"] == "DRONE"]
        lines.append(f"[{role}] {len(files)} kare  (drone {len(dr)}, negatif {len(rows) - len(dr)}), "
                     f"{len({r['video'] for r in rows})} farkli video")
        lines.append(f"  sinif: {dict(Counter(r['cls'] for r in rows))}")
        lines.append(f"  drone oturum (grup): {dict(Counter(r['group'] for r in dr))}")
        lines.append(f"  drone mesafe: {dict(Counter(r['dist'] for r in dr))}")
        lines.append(f"  drone video sayisi: {len({r['video'] for r in dr})}")
        lines.append("")
    report = "\n".join(lines)
    print(report)
    with open(os.path.join(OUT, "secim_raporu.txt"), "w", encoding="utf-8") as fh:
        fh.write(report + "\n")
    print(f"Kaydedildi: {OUT}")


if __name__ == "__main__":
    main()
