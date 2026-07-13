"""Tum modelleri kurate edilmis gercek sette kiyaslar."""
from ultralytics import YOLO

REAL_YAML = r"D:\Program Files(19)\drone-synth-data\real_curated.yaml"

MODELS = {
    "v5b ep50 (n, uretim)": r"D:\Program Files(19)\drone-synth-data\runs\detect\train3\weights\best.pt",
    "v5d s ep30":           r"D:\Program Files(19)\drone-synth-data\runs\detect\train5\weights\epoch30.pt",
    "v5d s ep40":           r"D:\Program Files(19)\drone-synth-data\runs\detect\train5\weights\epoch40.pt",
    "v5d s ep45":           r"D:\Program Files(19)\drone-synth-data\runs\detect\train5\weights\epoch45.pt",
    "v5d s ep50 (last)":    r"D:\Program Files(19)\drone-synth-data\runs\detect\train5\weights\last.pt",
    "v5d s best":           r"D:\Program Files(19)\drone-synth-data\runs\detect\train5\weights\best.pt",
}

if __name__ == "__main__":
    results = {}
    for name, weights in MODELS.items():
        print(f"\n>>> {name} degerlendiriliyor...")
        model = YOLO(weights)
        m = model.val(data=REAL_YAML, split="test", workers=0)
        results[name] = m

    print("\n" + "=" * 55)
    print(f"{'Model':<22} {'mAP50':>8} {'mAP50-95':>9} {'P':>7} {'R':>7}")
    print("-" * 55)
    for name, m in results.items():
        print(f"{name:<22} {m.box.map50:>8.4f} {m.box.map:>9.4f} "
              f"{m.box.mp:>7.4f} {m.box.mr:>7.4f}")
    print("=" * 55)