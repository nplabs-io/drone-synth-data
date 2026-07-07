"""Sentetik-egitimli modeli GERCEK drone goruntulerinde test eder."""
from ultralytics import YOLO

WEIGHTS = r"D:\Stable difuzyon\runs\detect\train4\weights\best.pt"
REAL_YAML = r"D:\Program Files(19)\drone-synth-data\real_test.yaml"

if __name__ == "__main__":
    model = YOLO(WEIGHTS)
    metrics = model.val(data=REAL_YAML, split="test", workers=0)

    print("\n" + "=" * 40)
    print("SIM-TO-REAL (gercek goruntuler)")
    print(f"mAP50      : {metrics.box.map50:.4f}")
    print(f"mAP50-95   : {metrics.box.map:.4f}")
    print(f"Precision  : {metrics.box.mp:.4f}")
    print(f"Recall     : {metrics.box.mr:.4f}")
    print("=" * 40)
