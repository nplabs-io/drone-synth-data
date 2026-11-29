"""
ek_analiz_abc.py — Sohbet 3 ek analiz (YENI EGITIM YOK, sadece olcum)
=====================================================================
run_abc.py bittikten sonra calistirilir. Hazir modelleri Svanstrom TEST'inde
iki yeni acidan olcer:

  [1] OTURUM BAZINDA: test'teki 3 drone cekim oturumu ayri ayri (sadece drone
      kareleri): mAP50, mAP50-95, recall. Model tek bir oturuma mi uymus, gorulur.
  [2] BIRKAC GUVEN ESIGINDE YANLIS ALARM: conf 0.10 / 0.25 / 0.50.
      - kare orani: negatif karelerin yuzde kacinda en az 1 "drone" kutusu
      - 1000 negatif kare basina yanlis kutu sayisi

    py -3.10 scripts\\ek_analiz_abc.py           # tum modeller
    py -3.10 scripts\\ek_analiz_abc.py --ozet    # sadece ozet

Olculen modeller:
  B  : runs\\detect\\v6_kontrol(_s1,_s2), v6_celdirici(_s1,_s2)  -> best.pt
  A/C: runs\\detect\\abc_n<N>_<kol>_s<seed>                      -> last.pt
Olmayan model atlanir. Biten model tekrar olculmez (outputs\\abc\\ek\\<tag>.csv).

Bu analiz ayar yapmak icin DEGIL, raporlamak icindir. Sonuca bakip egitim
tarifi degistirilmez.

Cikti: outputs\\abc\\ek_ozet.txt, outputs\\abc\\ek_ham.csv
"""

import argparse
import os

import pandas as pd
import yaml

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(BASE, "real_data", "svanstrom_ir")
RUNS = os.path.join(BASE, "runs", "detect")
ABC = os.path.join(BASE, "outputs", "abc")
EK = os.path.join(ABC, "ek")
LISTS = os.path.join(EK, "lists")

CONFS = (0.10, 0.25, 0.50)
N_LIST = (100, 200)
SEEDS = (42, 1, 2)
SUFFIX = {42: "", 1: "_s1", 2: "_s2"}
ARM_LABEL = {"gercek": "A: sadece gercek", "ckontrol": "C: Kontrol + gercek",
             "ccel": "C2: Celdirici + gercek", "b_kontrol": "B: Kontrol (sadece sentetik)",
             "b_cel": "B2: Celdirici (sadece sentetik)"}
ARM_ORDER = ["b_kontrol", "b_cel", "gercek", "ckontrol", "ccel"]


def models():
    out = []
    for arm, base in (("b_kontrol", "v6_kontrol"), ("b_cel", "v6_celdirici")):
        for s in SEEDS:
            out.append((f"{base}{SUFFIX[s]}", 0, arm, s,
                        os.path.join(RUNS, base + SUFFIX[s], "weights", "best.pt")))
    for s in SEEDS:
        for n in N_LIST:
            for arm in ("gercek", "ckontrol", "ccel"):
                name = f"abc_n{n}_{arm}_s{s}"
                out.append((name, n, arm, s, os.path.join(RUNS, name, "weights", "last.pt")))
    return out


def write_list(name, files):
    lst = os.path.join(LISTS, name + ".txt")
    with open(lst, "w") as f:
        for fn in files:
            f.write(os.path.join(DATA, "test", "images", fn) + "\n")
    yml = os.path.join(LISTS, name + ".yaml")
    with open(yml, "w") as f:
        yaml.dump({"path": DATA, "train": lst, "val": lst, "names": {0: "drone"}}, f)
    return yml


def measure(tag, weights, sessions, neg):
    from ultralytics import YOLO
    model = YOLO(weights)
    rows = []
    for g, yml in sessions.items():
        m = model.val(data=yml, imgsz=640, batch=32, conf=0.001, iou=0.6, device=0,
                      workers=2, plots=False, verbose=False,
                      project=os.path.join(BASE, "runs", "ek_analiz"), name=f"{tag}_g{g}",
                      exist_ok=True)
        rows.append({"olcu": "oturum", "anahtar": str(g), "mAP50": round(m.box.map50, 4),
                     "mAP50_95": round(m.box.map, 4), "R": round(m.box.mr, 4)})
    # negatifler bir kez, en dusuk esikte; sonra esiklere gore sayilir
    confs_per_img = {c: [] for c in neg}
    for cls, files in neg.items():
        paths = [os.path.join(DATA, "test", "images", f) for f in files]
        for i in range(0, len(paths), 64):
            for r in model.predict(paths[i:i + 64], imgsz=640, conf=min(CONFS),
                                   device=0, verbose=False):
                confs_per_img[cls].append(r.boxes.conf.tolist() if len(r.boxes) else [])
    for t in CONFS:
        all_imgs = []
        for cls, lst in confs_per_img.items():
            hit = sum(any(c >= t for c in cs) for cs in lst)
            boxes = sum(sum(c >= t for c in cs) for cs in lst)
            rows.append({"olcu": "ya_oran", "anahtar": f"{cls}@{t:.2f}",
                         "deger": round(hit / max(1, len(lst)), 4)})
            rows.append({"olcu": "ya_1000", "anahtar": f"{cls}@{t:.2f}",
                         "deger": round(1000 * boxes / max(1, len(lst)), 1)})
            all_imgs += lst
        boxes = sum(sum(c >= t for c in cs) for cs in all_imgs)
        hit = sum(any(c >= t for c in cs) for cs in all_imgs)
        rows.append({"olcu": "ya_oran", "anahtar": f"TUM@{t:.2f}",
                     "deger": round(hit / max(1, len(all_imgs)), 4)})
        rows.append({"olcu": "ya_1000", "anahtar": f"TUM@{t:.2f}",
                     "deger": round(1000 * boxes / max(1, len(all_imgs)), 1)})
    df = pd.DataFrame(rows)
    df.insert(0, "model", tag)
    return df


def fmt(s):
    return f"{s.mean():.3f} [{s.min():.3f}-{s.max():.3f}]"


def summarize():
    parts = []
    for tag, n, arm, s, _ in models():
        p = os.path.join(EK, f"{tag}.csv")
        if os.path.exists(p):
            d = pd.read_csv(p)
            d["N"], d["kol"], d["seed"] = n, arm, s
            parts.append(d)
    if not parts:
        print("Ek analiz sonucu yok.")
        return
    df = pd.concat(parts, ignore_index=True)
    df.to_csv(os.path.join(ABC, "ek_ham.csv"), index=False)

    L = ["=" * 78, "EK ANALIZ (Svanstrom TEST, imgsz 640) — ort [min-max] seed'ler uzerinden",
         "N=0: sadece sentetik (B). A/C/C2: ayni N gercek goruntu.", "=" * 78]

    # [1] oturum bazinda
    ses = df[df["olcu"] == "oturum"]
    groups = sorted(ses["anahtar"].unique(), key=str)
    L.append("\n[1] OTURUM BAZINDA mAP50 (sadece drone kareleri)")
    L.append(f"  {'N':>4} {'kol':<34}" + "".join(f"{'oturum ' + g:>26}" for g in groups))
    for n in sorted(df["N"].unique()):
        for arm in ARM_ORDER:
            g = ses[(ses["N"] == n) & (ses["kol"] == arm)]
            if g.empty:
                continue
            cells = "".join(f"{fmt(g[g['anahtar'] == k]['mAP50']):>26}" for k in groups)
            L.append(f"  {n:>4} {ARM_LABEL[arm] + f' ({g.seed.nunique()} seed)':<34}{cells}")
    L.append("\n  Eslestirilmis fark (ayni N, ayni seed), oturum bazinda mAP50: kol - A")
    for n in N_LIST:
        for arm in ("ckontrol", "ccel"):
            line = f"  N={n} {ARM_LABEL[arm]:<26}"
            for k in groups:
                a = ses[(ses.N == n) & (ses.kol == "gercek") & (ses.anahtar == k)].set_index("seed")["mAP50"]
                c = ses[(ses.N == n) & (ses.kol == arm) & (ses.anahtar == k)].set_index("seed")["mAP50"]
                common = sorted(set(a.index) & set(c.index))
                if common:
                    d = [c[s] - a[s] for s in common]
                    line += f"  oturum {k}: {sum(d)/len(d):+.3f} ({sum(x > 0 for x in d)}/{len(d)} seed +)"
            L.append(line)

    # [2] yanlis alarm, birkac esik
    for olcu, baslik, f in (("ya_oran", "YANLIS ALARM KARE ORANI (negatif karelerin yuzde kacinda >=1 kutu)", "{:.1%}"),
                             ("ya_1000", "1000 NEGATIF KARE BASINA YANLIS KUTU", "{:.0f}")):
        L.append(f"\n[2] {baslik} — TUM negatifler")
        L.append(f"  {'N':>4} {'kol':<34}" + "".join(f"{'conf ' + format(t, '.2f'):>22}" for t in CONFS))
        sub = df[df["olcu"] == olcu]
        for n in sorted(df["N"].unique()):
            for arm in ARM_ORDER:
                g = sub[(sub["N"] == n) & (sub["kol"] == arm)]
                if g.empty:
                    continue
                cells = ""
                for t in CONFS:
                    v = g[g["anahtar"] == f"TUM@{t:.2f}"]["deger"]
                    cells += f"{f.format(v.mean()) + ' [' + f.format(v.min()) + '-' + f.format(v.max()) + ']':>22}"
                L.append(f"  {n:>4} {ARM_LABEL[arm] + f' ({g.seed.nunique()} seed)':<34}{cells}")
    L.append("\n  Sinif bazinda (kus/ucak/helikopter) degerler ek_ham.csv'de.")
    txt = "\n".join(L)
    print(txt)
    with open(os.path.join(ABC, "ek_ozet.txt"), "w", encoding="utf-8") as fh:
        fh.write(txt + "\n")
    print(f"\nKaydedildi: {os.path.join(ABC, 'ek_ozet.txt')}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ozet", action="store_true")
    args = ap.parse_args()
    if args.ozet:
        summarize()
        return

    os.makedirs(LISTS, exist_ok=True)
    meta = pd.read_csv(os.path.join(DATA, "meta.csv"))
    test = meta[meta["split"] == "test"]
    drone = test[test["cls"] == "DRONE"]
    sessions = {g: write_list(f"oturum_{g}", d["file"]) for g, d in drone.groupby("group")}
    print(f"Test drone oturumlari: { {g: len(d) for g, d in drone.groupby('group')} }")
    neg = {c: test[test["cls"] == c]["file"].tolist() for c in ("BIRD", "AIRPLANE", "HELICOPTER")}

    todo = models()
    for i, (tag, n, arm, s, w) in enumerate(todo, 1):
        out = os.path.join(EK, f"{tag}.csv")
        if os.path.exists(out):
            print(f"({i}/{len(todo)}) {tag}: zaten olculmus, atlandi")
            continue
        if not os.path.exists(w):
            print(f"({i}/{len(todo)}) {tag}: model yok, atlandi ({w})")
            continue
        print(f"({i}/{len(todo)}) {tag}: olculuyor...")
        measure(tag, w, sessions, neg).to_csv(out, index=False)
    summarize()


if __name__ == "__main__":
    main()
