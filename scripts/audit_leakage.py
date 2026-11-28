"""
audit_leakage.py
================
Gercek test seti ile ince ayar (fine-tune) seti arasinda veri sizintisi var mi,
ve test seti video karelerinden mi olusuyor, bunu olcer.

Blender'a GEREK YOK. Sadece Pillow:
    pip install pillow

Kullanim (proje kokunden):
    python scripts\\audit_leakage.py --test <test_images_klasoru> --train <finetune_images_klasoru>

Cikti (outputs\\audit\\):
    rapor.txt          -> ozet ve karar
    cross_matches.csv  -> test ile finetune arasinda benzer cift listesi
    test_clusters.csv  -> test icinde birbirine cok benzeyen gruplar (video karesi isareti)
    cross_preview.png  -> en benzer 12 cift yan yana (gozle kontrol)
"""

import argparse
import csv
import hashlib
import os
import re
from collections import Counter, defaultdict

from PIL import Image, ImageDraw

IMG_EXT = (".png", ".jpg", ".jpeg", ".bmp", ".webp")
NEAR_DUP = 5    # Hamming <= 5  : neredeyse ayni goruntu
SIMILAR = 10    # Hamming <= 10 : ayni sahne / ardisik kare olabilir

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_OUT = os.path.join(BASE, "outputs", "audit")


def list_images(folder):
    out = []
    for root, _, files in os.walk(folder):
        for f in files:
            if f.lower().endswith(IMG_EXT):
                out.append(os.path.join(root, f))
    return sorted(out)


def dhash(path, size=8):
    """64 bitlik fark hash'i: boyut/kalite degisse de benzer goruntude benzer kalir."""
    img = Image.open(path).convert("L").resize((size + 1, size), Image.LANCZOS)
    px = list(img.getdata())
    bits = 0
    for row in range(size):
        for col in range(size):
            left = px[row * (size + 1) + col]
            right = px[row * (size + 1) + col + 1]
            bits = (bits << 1) | (1 if left > right else 0)
    return bits


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def name_stem(path):
    """'video3_frame_0012.jpg' -> 'video#_frame_#' : rakamlar atilinca kalan kok."""
    base = os.path.splitext(os.path.basename(path))[0].lower()
    return re.sub(r"\d+", "#", base)


def ham(a, b):
    return bin(a ^ b).count("1")


def index(paths, label):
    print(f"{label}: {len(paths)} goruntu hashleniyor...")
    data = []
    for i, p in enumerate(paths, 1):
        try:
            with Image.open(p) as im:
                size = im.size
            data.append({"path": p, "dh": dhash(p), "md5": md5(p), "size": size})
        except Exception as e:
            print(f"  okunamadi: {p} ({e})")
        if i % 200 == 0:
            print(f"  {i}/{len(paths)}")
    return data


def clusters(items, thr):
    """Birbirine thr'den yakin goruntuleri ayni gruba toplar (union-find)."""
    parent = list(range(len(items)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            if ham(items[i]["dh"], items[j]["dh"]) <= thr:
                parent[find(i)] = find(j)

    groups = defaultdict(list)
    for i in range(len(items)):
        groups[find(i)].append(i)
    return [g for g in groups.values() if len(g) > 1]


def cross_matches(test, train, thr):
    """Her test goruntusu icin finetune setindeki en yakin goruntuyu bulur."""
    out = []
    for t in test:
        best = None
        for r in train:
            d = ham(t["dh"], r["dh"])
            if best is None or d < best[0]:
                best = (d, r)
        if best is not None and best[0] <= thr:
            out.append((best[0], t, best[1]))
    out.sort(key=lambda x: x[0])
    return out


def preview(pairs, out_path, n=12, thumb=220):
    pairs = pairs[:n]
    if not pairs:
        return
    W = thumb * 2 + 30
    H = (thumb + 26) * len(pairs)
    sheet = Image.new("RGB", (W, H), (30, 30, 30))
    d = ImageDraw.Draw(sheet)
    for k, (dist, t, r) in enumerate(pairs):
        y = k * (thumb + 26)
        for x, item in ((0, t), (thumb + 30, r)):
            im = Image.open(item["path"]).convert("RGB")
            im.thumbnail((thumb, thumb))
            sheet.paste(im, (x, y + 22))
        d.text((4, y + 4), f"hamming={dist}   SOL: TEST   SAG: FINETUNE", fill=(255, 220, 0))
    sheet.save(out_path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", required=True, help="gercek test goruntuleri klasoru")
    ap.add_argument("--train", required=True, help="gercek finetune goruntuleri klasoru")
    ap.add_argument("--out", default=DEFAULT_OUT)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    test = index(list_images(args.test), "TEST")
    train = index(list_images(args.train), "FINETUNE")
    if not test or not train:
        print("Klasorlerden biri bos, yol kontrol et.")
        return

    # 1) Birebir ayni dosyalar
    train_md5 = {r["md5"] for r in train}
    exact_cross = [t for t in test if t["md5"] in train_md5]
    test_md5_counts = Counter(t["md5"] for t in test)
    exact_in_test = sum(c - 1 for c in test_md5_counts.values() if c > 1)

    # 2) Gorsel benzerlik: test <-> finetune
    print("Test <-> finetune karsilastiriliyor...")
    cross = cross_matches(test, train, SIMILAR)
    cross_near = [c for c in cross if c[0] <= NEAR_DUP]

    # 3) Test icinde video karesi kumelenmesi
    print("Test ici benzerlik kumeleri araniyor...")
    groups = clusters(test, SIMILAR)
    in_groups = sum(len(g) for g in groups)
    coverage = in_groups / len(test)

    # 4) Dosya adi kokleri
    test_stems = Counter(name_stem(t["path"]) for t in test)
    train_stems = Counter(name_stem(r["path"]) for r in train)
    shared_stems = sorted(set(test_stems) & set(train_stems))

    # 5) Cozunurluk dagilimi
    test_sizes = Counter(t["size"] for t in test).most_common(5)
    train_sizes = Counter(r["size"] for r in train).most_common(5)

    # CSV'ler
    with open(os.path.join(args.out, "cross_matches.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["hamming", "test_path", "finetune_path"])
        for dist, t, r in cross:
            w.writerow([dist, t["path"], r["path"]])
    with open(os.path.join(args.out, "test_clusters.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["cluster_id", "size", "path"])
        for cid, g in enumerate(sorted(groups, key=len, reverse=True)):
            for i in g:
                w.writerow([cid, len(g), test[i]["path"]])
    preview(cross, os.path.join(args.out, "cross_preview.png"))

    # Karar
    verdict = []
    if exact_cross or cross_near:
        verdict.append("SIZINTI VAR: test ile finetune arasinda ayni/neredeyse ayni goruntuler bulundu.")
    elif cross:
        verdict.append("SUPHELI: ayni sahneden olabilecek benzer ciftler var, cross_preview.png ile gozle kontrol et.")
    else:
        verdict.append("Test ile finetune arasinda gorsel sizinti bulunmadi.")
    if coverage > 0.30:
        verdict.append(f"TEST SETI BUYUK OLCUDE KUMELI (%{coverage*100:.0f}): muhtemelen video kareleri, sahne bazli bolme gerekir.")
    elif coverage > 0.10:
        verdict.append(f"Test setinde orta duzey kumelenme (%{coverage*100:.0f}): bazi kaynaklar video olabilir.")
    else:
        verdict.append(f"Test seti buyuk olcude bagimsiz goruntulerden olusuyor (kumelenme %{coverage*100:.0f}).")
    if shared_stems:
        verdict.append(f"UYARI: {len(shared_stems)} dosya adi koku iki sette ortak, ayni kaynaktan gelmis olabilir.")

    lines = [
        "=" * 60,
        "VERI SIZINTISI DENETIMI",
        "=" * 60,
        f"Test: {len(test)} goruntu   ({args.test})",
        f"Finetune: {len(train)} goruntu   ({args.train})",
        "",
        "[1] Birebir ayni dosya",
        f"  test icinde tekrar eden: {exact_in_test}",
        f"  test ile finetune arasinda ortak: {len(exact_cross)}",
        "",
        "[2] Gorsel benzerlik (test -> en yakin finetune)",
        f"  neredeyse ayni (hamming <= {NEAR_DUP}): {len(cross_near)}",
        f"  benzer (hamming <= {SIMILAR}): {len(cross)}",
        "",
        "[3] Test ici kumelenme (video karesi isareti)",
        f"  kume sayisi: {len(groups)}",
        f"  kumelerdeki goruntu: {in_groups} (%{coverage*100:.1f})",
        f"  en buyuk 5 kume boyutu: {sorted((len(g) for g in groups), reverse=True)[:5]}",
        "",
        "[4] Dosya adi kokleri (rakamlar atilmis)",
        f"  test en sik 5: {test_stems.most_common(5)}",
        f"  finetune en sik 5: {train_stems.most_common(5)}",
        f"  ortak kok sayisi: {len(shared_stems)}  ornek: {shared_stems[:5]}",
        "",
        "[5] Cozunurluk (en sik 5)",
        f"  test: {test_sizes}",
        f"  finetune: {train_sizes}",
        "",
        "KARAR",
    ] + [f"  - {v}" for v in verdict]

    report = "\n".join(lines)
    print("\n" + report)
    with open(os.path.join(args.out, "rapor.txt"), "w", encoding="utf-8") as f:
        f.write(report + "\n")
    print(f"\nCiktilar: {args.out}")


if __name__ == "__main__":
    main()
