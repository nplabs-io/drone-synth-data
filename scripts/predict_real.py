"""Modelin gercek goruntulerdeki tahminlerini cizer — hata tespiti icin."""
from ultralytics import YOLO

WEIGHTS = r"D:\Stable difuzyon\runs\detect\train4\weights\best.pt"
REAL_IMGS = r"D:\Program Files(19)\drone-synth-data\real_test\all dataset v2\test\images"

if __name__ == "__main__":
    model = YOLO(WEIGHTS)
    model.predict(source=REAL_IMGS, save=True, conf=0.25, imgsz=640, max_det=10)
    print("Tahminler runs/detect/predict* klasorune cizildi.")