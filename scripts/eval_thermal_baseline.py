"""
eval_thermal_baseline.py
========================
Bir YOLO modelini Svanstrom IR test bolumunde sinar. Egitim YAPMAZ, sadece olcer.

Gerekenler:
    pip install ultralytics pandas

Once build_svanstrom_ir.py calismis olmali (real_data\\svanstrom_ir\\ dolu).

Kullanim (proje kokunden):
    python scripts\\eval_thermal_baseline.py --weights runs\\detect\\<v5b_klasoru>\\weights\\best.pt --tag v5b

Ne olcer (her imgsz icin ayri):
  [A] Tum test (drone + negatif): mAP50, mAP50-95, Precision, Recall
  [B] Mesafe grubuna gore (sadece drone kareleri): CLOSE / MEDIUM / DISTANT mAP50
  [C] Yanlis alarm: kus / ucak / helikopter karelerinin yuzde kacinda model
      conf >= 0.25 ile "drone" dedi (0.25 = Ultralytics'in varsayilan esigi)

imgsz notu: Svanstrom kareleri 320x256. Model 640'ta egitildi.
  640 -> YOLO goruntuyu 2 kat buyutur (ANA SONUC, egitim boyutuyla ayni)
  320 -> dogal boyut (YAN BILGI)

Cikti: outputs\\baseline_svanstrom\\<tag>_results.csv ve <tag>_results.txt
"""

import argparse
import os

import pandas as pd
import yaml
from ultralytics import YOLO

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(BASE, "real_data", "svanstrom_ir")
OUT = os.path.join(BASE, "outputs", "baseline_svanstrom")
CONF_ALARM = 0.25


def write_list(name, files, split):
    """Goruntu yolu listesi + bu listeyi gosteren dataset yaml'i yazar."""
    lst = os.path.join(OUT, "lists", name + ".txt")
    with open(lst, "w") as f:
        for fn in files:
            f.write(os.path.join(DATA, split, "images", fn) + "\n")
    yml = os.path.join(OUT, "lists", name + ".yaml")
    with open(yml, "w") as f:
        yaml.dump({"path": DATA, "train": lst, "val": lst, "names": {0: "drone"}}, f)
    return yml


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--tag", default="model")
    ap.add_argument("--imgsz", type=int, nargs="+", default=[640, 320])
    ap.add_argument("--split", default="test")
    ap.add_argument("--device", default="0")
    args = ap.parse_args()

    os.makedirs(os.path.join(OUT, "lists"), exist_ok=True)
    meta = pd.read_csv(os.path.join(DATA, "meta.csv"))
    meta = meta[meta["split"] == args.split]
    if meta.empty:
        raise SystemExit(f"meta.csv'de '{args.split}' bolumu yok. Once build_svanstrom_ir.py.")

    subsets = {"all": write_list(f"{args.split}_all", meta["file"], args.split)}
    drone = meta[meta["cls"] == "DRONE"]
    for d in ("CLOSE", "MEDIUM", "DISTANT"):
        files = drone[drone["dist"] == d]["file"]
        if len(files):
            subsets[d.lower()] = write_list(f"{args.split}_{d.lower()}", files, args.split)

    model = YOLO(args.weights)
    rows = []
    for imgsz in args.imgsz:
        for sub, yml in subsets.items():
            m = model.val(data=yml, imgsz=imgsz, batch=32, conf=0.001, iou=0.6,
                          device=args.device, workers=2, plots=(sub == "all"),
                          project=os.path.join(BASE, "runs", "baseline_svanstrom"),
                          name=f"{args.tag}_{sub}_{imgsz}", exist_ok=True, verbose=False)
            rows.append({"imgsz": imgsz, "subset": sub,
                         "n_img": int((meta["file"] if sub == "all" else
                                       drone[drone["dist"] == sub.upper()]["file"]).shape[0]),
                         "mAP50": round(m.box.map50, 4), "mAP50_95": round(m.box.map, 4),
                         "P": round(m.box.mp, 4), "R": round(m.box.mr, 4)})

        # yanlis alarm: negatif karelerde conf>=0.25 kutu cikan goruntu orani
        for cls in ("BIRD", "AIRPLANE", "HELICOPTER"):
            files = meta[meta["cls"] == cls]["file"].tolist()
            paths = [os.path.join(DATA, args.split, "images", f) for f in files]
            hit = 0
            for i in range(0, len(paths), 64):
                for r in model.predict(paths[i:i + 64], imgsz=imgsz, conf=CONF_ALARM,
                                       device=args.device, verbose=False):
                    hit += len(r.boxes) > 0
            rows.append({"imgsz": imgsz, "subset": f"false_alarm_{cls.lower()}",
                         "n_img": len(paths), "false_alarm_rate": round(hit / max(1, len(paths)), 4)})

    df = pd.DataFrame(rows)
    df.insert(0, "model", args.tag)
    csv_path = os.path.join(OUT, f"{args.tag}_results.csv")
    df.to_csv(csv_path, index=False)
    txt = df.to_string(index=False)
    with open(os.path.join(OUT, f"{args.tag}_results.txt"), "w", encoding="utf-8") as f:
        f.write(f"weights: {args.weights}\nsplit: {args.split}\n\n{txt}\n")
    print("\n" + "=" * 70 + "\n" + txt + "\n" + "=" * 70)
    print(f"Kaydedildi: {csv_path}")


if __name__ == "__main__":
    main()
