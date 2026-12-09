
from pathlib import Path
import json
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULT_DIR = ROOT / "results" / "common"

# Đọc kết quả tổng hợp
df = pd.read_csv(RESULT_DIR / "model_comparison.csv")

summary = {
    "project": "Multimodal Fake News Detection",
    "dataset": "ReCOVery",
    "label_definition": {
        "0": "Unreliable",
        "1": "Reliable"
    },
    "common_dataset": {
        "train": 873,
        "validation": 188,
        "test": 189,
        "total": 1250
    },
    "models": {
        "Text-only": {
            "method": "TF-IDF + Logistic Regression",
            "max_features": 10000,
            "ngram_range": [1, 2],
            "class_weight": "balanced"
        },
        "Image-only": {
            "method": "MobileNetV2 feature extraction + StandardScaler + Logistic Regression",
            "input_size": [224, 224],
            "feature_dimension": 1280,
            "class_weight": "balanced"
        },
        "Multimodal V2": {
            "method": "TF-IDF + MobileNetV2 + L2 normalization + feature concatenation + Logistic Regression",
            "text_dimension": 10000,
            "image_dimension": 1280,
            "total_dimension": 11280,
            "class_weight": "balanced"
        }
    },
    "results": df.to_dict(orient="records"),
    "limitations": [
        "Image availability differs substantially between the two label classes.",
        "Results are evaluated on the image-available common subset.",
        "Reliability labels represent source reliability in ReCOVery, not independent verification of every news claim."
    ]
}

output_path = RESULT_DIR / "experiment_summary.json"

with open(output_path, "w", encoding="utf-8") as f:
    json.dump(summary, f, ensure_ascii=False, indent=4)

print("Đã lưu tóm tắt thực nghiệm:")
print(output_path)
print("\nSố dòng kết quả:", len(df))
print("Các mô hình:", df["model"].unique().tolist())
print("Các tập dữ liệu:", df["split"].unique().tolist())
