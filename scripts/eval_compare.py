"""Tum modelleri kurate edilmis gercek sette kiyaslar."""
from ultralytics import YOLO

REAL_YAML = r"D:\Program Files(19)\drone-synth-data\real_curated.yaml"

MODELS = {
    "v1 blur (train3)": r"D:\Stable difuzyon\runs\detect\train3\weights\best.pt",
    "v2 sky  (train4)": r"D:\Stable difuzyon\runs\detect\train4\weights\best.pt",
    "v3 merged (train5)": r"D:\Stable difuzyon\runs\detect\train5\weights\best.pt",
    "v4 e100 (train)": r"D:\Program Files(19)\drone-synth-data\runs\detect\train\weights\best.pt",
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