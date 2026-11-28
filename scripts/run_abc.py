"""
run_abc.py — Sohbet 3 asil deney kosturucusu (gece, gozetimsiz)
================================================================
Once secim_abc.py calismis olmali (outputs\\abc\\n100, n200, izleme).

    py -3.10 scripts\\run_abc.py --smoke     # deneme: 3 kol x 1 epoch, ~5-10 dk
    py -3.10 scripts\\run_abc.py             # asil: 18 kosu + sinav, gece
    py -3.10 scripts\\run_abc.py --ozet      # sadece ozet tablosu

Kollar (hepsinde AYNI gercek goruntuler, AYNI tarif):
  gercek   (A)  : yolov8n.pt (COCO) -> N gercek goruntuyle egitim
  ckontrol (C)  : v6_kontrol modeli (sadece sentetik) -> ayni N gercekle ince ayar
  ccel     (C2) : v6_celdirici modeli (sadece sentetik) -> ayni N gercekle ince ayar
  B (sadece sentetik) yeniden egitilmez; Sohbet 2 sonuclari ozete eklenir.

Seed eslesmesi: seed 42 <- v6_kontrol, seed 1 <- v6_kontrol_s1, seed 2 <- v6_kontrol_s2
(Celdirici icin ayni). N: 100, 200.
Tarif: 100 epoch, erken durdurma kapali, SON TUR (last.pt) sinava girer.
Dogrulama: outputs\\abc\\izleme (sadece egri izlemek icin; model secmez).

Siralama: once seed 42'nin tum kollari, sonra seed 1, sonra seed 2. Gece yarida
kalirsa elde en azindan tam bir seed karsilastirmasi olur.
Kaldigi yerden devam eder: sinav sonucu olan kosu atlanir; yarim kalmis kosu
(run_info.txt yok) silinip bastan egitilir. Bir kosu cokerse digerlerine gecer.

Kayit: outputs\\abc\\kosu_gunlugu.txt, outputs\\abc\\ozet.csv, outputs\\abc\\ozet.txt
Sinav sonuclari: outputs\\baseline_svanstrom\\abc_*_results.csv (her zamanki yer)
"""

import argparse
import datetime
import os
import shutil
import subprocess
import sys
import time

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS = os.path.join(BASE, "scripts")
RUNS = os.path.join(BASE, "runs", "detect")
ABC = os.path.join(BASE, "outputs", "abc")
RESULTS = os.path.join(BASE, "outputs", "baseline_svanstrom")
LOG = os.path.join(ABC, "kosu_gunlugu.txt")

N_LIST = (100, 200)
SEEDS = (42, 1, 2)
SUFFIX = {42: "", 1: "_s1", 2: "_s2"}
EPOCHS = 100
ARMS = {
    "gercek": None,              # COCO
    "ckontrol": "v6_kontrol",
    "ccel": "v6_celdirici",
}
ARM_LABEL = {"gercek": "A: sadece gercek (COCO'dan)",
             "ckontrol": "C: Kontrol + gercek",
             "ccel": "C2: Celdirici + gercek"}


def log(msg):
    line = f"[{datetime.datetime.now():%Y-%m-%d %H:%M:%S}] {msg}"
    print(line, flush=True)
    os.makedirs(ABC, exist_ok=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def start_weights(arm, seed):
    if ARMS[arm] is None:
        return "yolov8n.pt"
    return os.path.join(RUNS, ARMS[arm] + SUFFIX[seed], "weights", "best.pt")


def check_inputs():
    problems = []
    for sub in ["izleme"] + [f"n{n}" for n in N_LIST]:
        if not os.path.isdir(os.path.join(ABC, sub, "images")):
            problems.append(f"secim klasoru yok: outputs\\abc\\{sub} (once secim_abc.py)")
    for arm in ARMS:
        for s in SEEDS:
            w = start_weights(arm, s)
            if w != "yolov8n.pt" and not os.path.exists(w):
                problems.append(f"baslangic modeli yok: {w}")
    if problems:
        sys.exit("DUR:\n  " + "\n  ".join(problems))


def train(name, n_dir, weights, seed, epochs, smoke=False):
    cmd = [sys.executable, os.path.join(SCRIPTS, "train_yolo.py"),
           "--src", n_dir, "--val", os.path.join(ABC, "izleme"),
           "--name", name, "--weights", weights, "--seed", str(seed),
           "--epochs", str(epochs), "--patience", "0", "--final", "last", "--workers", "4"]
    if smoke:
        cmd.append("--smoke")
    return subprocess.run(cmd, cwd=BASE).returncode


def evaluate(name, weights, split="test"):
    cmd = [sys.executable, os.path.join(SCRIPTS, "eval_thermal_baseline.py"),
           "--weights", weights, "--tag", name, "--imgsz", "640", "--split", split]
    return subprocess.run(cmd, cwd=BASE).returncode


def plan():
    jobs = []
    for s in SEEDS:
        for n in N_LIST:
            for arm in ARMS:
                jobs.append((f"abc_n{n}_{arm}_s{s}", n, arm, s))
    return jobs


def run_all():
    check_inputs()
    jobs = plan()
    log(f"BASLADI: {len(jobs)} kosu, {EPOCHS} epoch, son tur (last.pt)")
    failed, durations = [], []
    for i, (name, n, arm, s) in enumerate(jobs, 1):
        res_csv = os.path.join(RESULTS, f"{name}_results.csv")
        run_dir = os.path.join(RUNS, name)
        last = os.path.join(run_dir, "weights", "last.pt")
        if os.path.exists(res_csv):
            log(f"({i}/{len(jobs)}) {name}: zaten bitmis, atlandi")
            continue
        t0 = time.time()
        if os.path.isdir(run_dir) and not os.path.exists(os.path.join(run_dir, "run_info.txt")):
            log(f"({i}/{len(jobs)}) {name}: yarim kalmis kosu bulundu, silinip bastan egitiliyor")
            shutil.rmtree(run_dir)
        if not os.path.isdir(run_dir):
            w = start_weights(arm, s)
            log(f"({i}/{len(jobs)}) {name}: egitim basliyor (baslangic: {os.path.relpath(w, BASE) if os.path.isabs(w) else w})")
            rc = train(name, os.path.join(ABC, f"n{n}"), w, s, EPOCHS)
            if rc != 0 or not os.path.exists(last):
                log(f"({i}/{len(jobs)}) {name}: EGITIM HATASI (kod {rc}), sonrakine geciliyor")
                failed.append(name)
                continue
        rc = evaluate(name, last)
        if rc != 0:
            log(f"({i}/{len(jobs)}) {name}: SINAV HATASI (kod {rc})")
            failed.append(name)
            continue
        dt = time.time() - t0
        durations.append(dt)
        left = sum(1 for j in jobs[i:] if not os.path.exists(os.path.join(RESULTS, f"{j[0]}_results.csv")))
        eta = left * (sum(durations) / len(durations)) / 60
        log(f"({i}/{len(jobs)}) {name}: bitti, {dt/60:.1f} dk. Kalan tahmini: {eta:.0f} dk")
    log(f"BITTI. Hatali kosu: {failed if failed else 'yok'}")
    summarize()


def run_smoke():
    check_inputs()
    log("DENEME KOSUSU: 3 kol x 1 epoch, N=100, seed 42")
    ok = True
    for arm in ARMS:
        name = f"abc_smoke_{arm}"
        rc = train(name, os.path.join(ABC, "n100"), start_weights(arm, 42), 42, 1, smoke=True)
        last = os.path.join(RUNS, name, "weights", "last.pt")
        good = rc == 0 and os.path.exists(last)
        ok &= good
        log(f"  {name}: egitim {'TAMAM' if good else 'HATA (kod ' + str(rc) + ')'}")
    # sinav kodunu da dene; dondurulmus teste bakmamak icin havuz uzerinde
    last = os.path.join(RUNS, "abc_smoke_gercek", "weights", "last.pt")
    if os.path.exists(last):
        rc = evaluate("abc_smoke_gercek", last, split="finetune_pool")
        ok &= rc == 0
        log(f"  sinav kodu (havuz uzerinde, anlamsiz sayi): {'TAMAM' if rc == 0 else 'HATA'}")
    log("DENEME SONUCU: " + ("HER SEY CALISIYOR, gece kosusuna hazir" if ok else "HATA VAR, gece kosusunu baslatma"))


# ----------------------------------------------------------------- ozet
def metrics(csv_path):
    import pandas as pd
    df = pd.read_csv(csv_path)
    df = df[df["imgsz"] == 640]
    out = {}
    for _, r in df.iterrows():
        sub = r["subset"]
        if sub == "all":
            out.update({"mAP50": r["mAP50"], "mAP50_95": r["mAP50_95"], "P": r["P"], "R": r["R"]})
        elif sub in ("close", "medium", "distant"):
            out[sub] = r["mAP50"]
        elif sub.startswith("false_alarm_"):
            out["ya_" + sub.replace("false_alarm_", "")] = r["false_alarm_rate"]
    return out


def summarize():
    import pandas as pd
    cols = ["mAP50", "mAP50_95", "P", "R", "close", "medium", "distant",
            "ya_bird", "ya_airplane", "ya_helicopter"]
    rows = []
    # B: sadece sentetik (Sohbet 2), N = 0
    for arm, base in (("ckontrol", "v6_kontrol"), ("ccel", "v6_celdirici")):
        for s in SEEDS:
            p = os.path.join(RESULTS, f"{base}{SUFFIX[s]}_results.csv")
            if os.path.exists(p):
                rows.append({"N": 0, "kol": arm, "seed": s, **metrics(p)})
    for name, n, arm, s in plan():
        p = os.path.join(RESULTS, f"{name}_results.csv")
        if os.path.exists(p):
            rows.append({"N": n, "kol": arm, "seed": s, **metrics(p)})
    if not rows:
        print("Ozet icin sonuc yok.")
        return
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(ABC, "ozet_ham.csv"), index=False)

    lines = ["=" * 78, "SOHBET 3 OZET  (Svanstrom test, imgsz 640; ort [min-max], seed sayisi)",
             "N=0 satirlari = B (sadece sentetik, Sohbet 2). ya_ = yanlis alarm orani.", "=" * 78]
    summary = []
    b_label = {"ckontrol": "B: Kontrol (sadece sentetik)", "ccel": "B2: Celdirici (sadece sentetik)"}
    for n in sorted(df["N"].unique()):
        for arm in ARMS:
            g = df[(df["N"] == n) & (df["kol"] == arm)]
            if g.empty:
                continue
            rec = {"N": n, "kol": ARM_LABEL[arm] if n else b_label[arm], "seed_sayisi": len(g)}
            for c in cols:
                if c in g:
                    rec[c] = f"{g[c].mean():.3f} [{g[c].min():.3f}-{g[c].max():.3f}]"
            summary.append(rec)
    sdf = pd.DataFrame(summary)
    sdf.to_csv(os.path.join(ABC, "ozet.csv"), index=False)
    for _, r in sdf.iterrows():
        lines.append(f"\nN={r['N']}  {r['kol']}  ({r['seed_sayisi']} seed)")
        for c in cols:
            if isinstance(r.get(c), str):
                lines.append(f"    {c:<14} {r[c]}")

    # eslestirilmis fark: ayni N, ayni seed -> C - A
    lines.append("\n" + "-" * 78 + "\nESLESTIRILMIS FARK (ayni N ve seed): kol - A, mAP50")
    for n in N_LIST:
        a = df[(df["N"] == n) & (df["kol"] == "gercek")].set_index("seed")
        for arm in ("ckontrol", "ccel"):
            c = df[(df["N"] == n) & (df["kol"] == arm)].set_index("seed")
            common = sorted(set(a.index) & set(c.index))
            if not common:
                continue
            diffs = [c.loc[s, "mAP50"] - a.loc[s, "mAP50"] for s in common]
            wins = sum(d > 0 for d in diffs)
            no_overlap = c["mAP50"].min() > a["mAP50"].max()
            lines.append(f"  N={n} {ARM_LABEL[arm]}: fark ort {sum(diffs)/len(diffs):+.3f}  "
                         f"(seed'ler: {', '.join(f'{d:+.3f}' for d in diffs)})  "
                         f"A'yi gectigi seed: {wins}/{len(common)}  "
                         f"aralik cakismiyor: {'EVET' if no_overlap else 'hayir'}")
    txt = "\n".join(lines)
    print(txt)
    with open(os.path.join(ABC, "ozet.txt"), "w", encoding="utf-8") as f:
        f.write(txt + "\n")
    print(f"\nKaydedildi: {os.path.join(ABC, 'ozet.txt')}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="deneme kosusu")
    ap.add_argument("--ozet", action="store_true", help="sadece ozet tablosu")
    args = ap.parse_args()
    if args.ozet:
        summarize()
    elif args.smoke:
        run_smoke()
    else:
        run_all()


if __name__ == "__main__":
    main()
