"""
train_yolo.py — v7
==================
Bir veya birden fazla kaynak klasordeki (images/ + labels/) goruntuleri
birlestirir, train/val olarak boler (ya da --val ile ayri dogrulama klasoru
kullanir), YOLOv8n'i egitir. Ultralytics gerekir (Python 3.10):

    py -3.10 scripts\\train_yolo.py --src outputs_v5b outputs_v6_base_aug --name v6_kontrol
    py -3.10 scripts\\train_yolo.py --src outputs\\abc\\n100 --val outputs\\abc\\izleme ^
        --weights runs\\detect\\v6_kontrol\\weights\\best.pt --epochs 100 --patience 0 ^
        --final last --name abc_n100_ckontrol_s42

v7'de degisenler (Sohbet 3, ince ayar):
- --weights: baslangic agirligi. Varsayilan yolov8n.pt (COCO). Ince ayarda
  sentetikle egitilmis modelin best.pt'si verilir.
- --val: ayri dogrulama klasoru. Verilirse --src'nin TAMAMI egitime gider,
  bolme yapilmaz. Verilmezse eski davranis (DATA_SEED ile %20 bolme).
- --patience: erken durdurma (Ultralytics'te 0 = kapali). Varsayilan 10.
- --final best|last: run_info'ya ve son kontrole hangi modelin yazilacagi.
  Ince ayarda 'last' (son tur) kullanilir; model secimi yapilmaz.
- --smoke: 1 epoch. Verinin %5'i sadece egitim seti >= 1000 goruntuyse
  (100 goruntunun %5'i 5 goruntu eder, anlamsiz).

v6'dan kalanlar:
- --src: birden fazla klasor. --name: kosu adi, model runs\\detect\\<n>\\weights\\.
- Her kosunun kendi veri klasoru dataset_<n>\\ (hard link, yer kaplamaz).
- Ayni dosya adi iki kaynakta varsa DURUR.
- --seed: egitim seed'i. Bolme seed'i (DATA_SEED) DEGISMEZ.
- --workers varsayilan 4 (8'de Windows "paging file too small" verdi).
- Tarif varsayilani v5b ile ayni: 50 epoch, imgsz 640, batch 16, patience 10.
- run_info.txt egitim BITTIKTEN sonra yazilir; varligi "kosu tamamlandi" demektir.
"""

import argparse
import datetime
import os
import random
import shutil
import sys

import yaml
from ultralytics import YOLO

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS = os.path.join(BASE, "runs", "detect")
VAL_SPLIT = 0.2
DATA_SEED = 42   # train/val bolmesi: TUM kollarda ayni kalmali


def link_or_copy(src, dst):
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def resolve(p):
    return p if os.path.isabs(p) else os.path.join(BASE, p)


def collect(srcs):
    files, missing, per_src = {}, 0, []
    for s in srcs:
        sd = resolve(s)
        img_dir, lbl_dir = os.path.join(sd, "images"), os.path.join(sd, "labels")
        if not os.path.isdir(img_dir):
            sys.exit(f"Klasor yok: {img_dir}")
        n = 0
        for f in sorted(os.listdir(img_dir)):
            if not f.lower().endswith(".png"):
                continue
            lbl = os.path.join(lbl_dir, os.path.splitext(f)[0] + ".txt")
            if not os.path.exists(lbl):
                missing += 1
                continue
            if f in files:
                sys.exit(f"DUR: '{f}' iki kaynakta da var ({os.path.dirname(files[f][0])} ve {img_dir}).")
            files[f] = (os.path.join(img_dir, f), lbl)
            n += 1
        per_src.append((s, n))
        print(f"  kaynak {s}: {n} goruntu")
    if missing:
        print(f"UYARI: {missing} goruntunun etiketi yok, atlandi.")
    return files, per_src


def write_split(ds_dir, files, train_set, val_set, val_files=None):
    if os.path.isdir(ds_dir):
        shutil.rmtree(ds_dir)          # sadece linkler silinir, kaynaklar durur
    for split, fl, src in (("train", train_set, files),
                           ("val", val_set, val_files if val_files is not None else files)):
        img_out = os.path.join(ds_dir, "images", split)
        lbl_out = os.path.join(ds_dir, "labels", split)
        os.makedirs(img_out)
        os.makedirs(lbl_out)
        for f in fl:
            img, lbl = src[f]
            link_or_copy(img, os.path.join(img_out, f))
            link_or_copy(lbl, os.path.join(lbl_out, os.path.basename(lbl)))
    yaml_path = os.path.join(ds_dir, "dataset.yaml")
    with open(yaml_path, "w") as f:
        yaml.dump({"path": ds_dir, "train": "images/train", "val": "images/val",
                   "names": {0: "drone"}}, f)
    return yaml_path


def build_dataset(srcs, ds_dir, val_src=None):
    files, per_src = collect(srcs)
    if not files:
        sys.exit("Goruntu bulunamadi.")

    if val_src:
        print("Dogrulama klasoru:")
        val_files, _ = collect([val_src])
        if not val_files:
            sys.exit(f"Dogrulama klasorunde goruntu yok: {val_src}")
        both = set(files) & set(val_files)
        if both:
            sys.exit(f"DUR: {len(both)} goruntu hem egitimde hem dogrulamada (ornek: {sorted(both)[0]}).")
        train_set, val_set = sorted(files), sorted(val_files)
        split_lines = [f"  bolme yok: --src tamami egitime ({len(train_set)}), "
                       f"dogrulama {val_src} ({len(val_set)})"]
        print(split_lines[0])
        yaml_path = write_split(ds_dir, files, train_set, val_set, val_files)
    else:
        rng = random.Random(DATA_SEED)
        groups = {}
        for f in sorted(files):
            groups.setdefault(f.split("_")[0], []).append(f)
        train_set, val_set, split_lines = [], [], []
        for prefix, fl in sorted(groups.items()):
            rng.shuffle(fl)
            n_val = max(1, int(len(fl) * VAL_SPLIT))
            val_set += fl[:n_val]
            train_set += fl[n_val:]
            line = f"  {prefix}: {len(fl)} -> train {len(fl) - n_val}, val {n_val}"
            split_lines.append(line)
            print(line)
        yaml_path = write_split(ds_dir, files, train_set, val_set)

    print(f"Toplam: train {len(train_set)}, val {len(val_set)}  -> {ds_dir}")
    return yaml_path, per_src, split_lines, len(train_set), len(val_set)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", nargs="+", required=True, help="images/ + labels/ iceren klasor(ler)")
    ap.add_argument("--val", default=None, help="ayri dogrulama klasoru (verilirse bolme yapilmaz)")
    ap.add_argument("--name", required=True, help="kosu adi (runs\\detect\\<n>)")
    ap.add_argument("--weights", default="yolov8n.pt", help="baslangic agirligi (varsayilan COCO)")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--patience", type=int, default=10, help="erken durdurma; 0 = kapali")
    ap.add_argument("--final", choices=("best", "last"), default="best",
                    help="raporlanacak model: best (dogrulamaya gore) ya da last (son tur)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=4,
                    help="veri yukleyici islem sayisi (8'de Windows sanal bellegi yetmedi)")
    ap.add_argument("--smoke", action="store_true", help="hizli deneme: 1 epoch")
    args = ap.parse_args()

    run_dir = os.path.join(RUNS, args.name)
    if os.path.isdir(run_dir) and not args.smoke:
        sys.exit(f"DUR: {run_dir} zaten var. Baska --name ver ya da klasoru sil.")

    weights = args.weights
    if weights != "yolov8n.pt":
        weights = resolve(weights)
        if not os.path.exists(weights):
            sys.exit(f"DUR: baslangic agirligi yok: {weights}")

    ds_dir = os.path.join(BASE, f"dataset_{args.name}")
    yaml_path, per_src, split_lines, n_tr, n_va = build_dataset(
        args.src, ds_dir, resolve(args.val) if args.val else None)

    print(f"Baslangic agirligi: {weights}")
    model = YOLO(weights)
    model.train(
        data=yaml_path,
        epochs=1 if args.smoke else args.epochs,
        imgsz=640,
        patience=args.patience,
        device=0,                      # RTX 4070
        batch=16,
        workers=args.workers,
        seed=args.seed,
        project=RUNS,
        name=args.name,
        exist_ok=args.smoke,
        fraction=0.05 if (args.smoke and n_tr >= 1000) else 1.0,
    )

    final = os.path.join(run_dir, "weights", f"{args.final}.pt")
    with open(os.path.join(run_dir, "run_info.txt"), "w", encoding="utf-8") as f:
        f.write(f"tarih: {datetime.datetime.now():%Y-%m-%d %H:%M}\n")
        f.write(f"komut: --src {' '.join(args.src)}"
                f"{' --val ' + args.val if args.val else ''} --name {args.name} "
                f"--weights {args.weights} --epochs {args.epochs} --patience {args.patience} "
                f"--final {args.final} --seed {args.seed} --workers {args.workers}"
                f"{' --smoke' if args.smoke else ''}\n")
        f.write(f"baslangic agirligi: {weights}\n")
        for s, n in per_src:
            f.write(f"kaynak: {s} ({n} goruntu)\n")
        f.write("\n".join(split_lines) + "\n")
        f.write(f"train {n_tr}, val {n_va}, data_seed {DATA_SEED}\n")
        f.write(f"raporlanan model: {final}\n")

    m = YOLO(final).val(data=yaml_path, project=RUNS, name=f"{args.name}_val",
                        exist_ok=True, verbose=False)
    print("\n" + "=" * 50)
    print(f"Kosu: {args.name}   (dogrulama seti — gercek sinav DEGIL)")
    print(f"mAP50 {m.box.map50:.4f}  mAP50-95 {m.box.map:.4f}  P {m.box.mp:.4f}  R {m.box.mr:.4f}")
    print(f"Model ({args.final}): {final}")
    print("=" * 50)


if __name__ == "__main__":
    main()
