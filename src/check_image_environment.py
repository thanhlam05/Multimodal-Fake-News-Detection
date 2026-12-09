
from pathlib import Path
import pandas as pd
import numpy as np
from PIL import Image
import tensorflow as tf

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "processed" / "common"

print("=" * 60)
print("KIỂM TRA MÔI TRƯỜNG IMAGE-ONLY")
print("=" * 60)

print("\nTensorFlow:", tf.__version__)
print("GPU khả dụng:", tf.config.list_physical_devices("GPU"))

for split in ["train", "validation", "test"]:
    df = pd.read_csv(DATA_DIR / f"{split}.csv")

    print(f"\n{split.upper()}: {len(df)} mẫu")

    sizes = []
    modes = {}
    formats = {}

    for image_path in df["image_path"].dropna().unique()[:30]:
        path = ROOT / image_path

        with Image.open(path) as img:
            sizes.append(img.size)
            modes[img.mode] = modes.get(img.mode, 0) + 1
            formats[img.format] = formats.get(img.format, 0) + 1

    print("Kích thước 30 ảnh đầu:")
    print(sizes)
    print("Chế độ màu:", modes)
    print("Định dạng:", formats)

# Kiểm tra khả năng khởi tạo MobileNetV2 với trọng số ImageNet
cache_dir = Path.home() / ".keras" / "models"

cached_weights = list(
    cache_dir.glob("mobilenet_v2_weights*")
) if cache_dir.exists() else []

print("\nTrọng số MobileNetV2 đã có trong cache:")
for path in cached_weights:
    print(path.name)

if not cached_weights:
    print("Chưa tìm thấy trọng số MobileNetV2 trong cache.")
