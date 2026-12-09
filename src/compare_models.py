
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULT_DIR = ROOT / "results" / "common"

# Các file kết quả của ba mô hình
files = {
    "Text-only": "text_common_metrics.csv",
    "Image-only": "image_common_metrics.csv",
    "Multimodal V2": "multimodal_v2_metrics.csv"
}

all_results = []

print("=" * 65)
print("TỔNG HỢP KẾT QUẢ BA MÔ HÌNH")
print("=" * 65)

# Đọc kết quả từng mô hình
for model_name, filename in files.items():
    file_path = RESULT_DIR / filename

    if not file_path.exists():
        raise FileNotFoundError(
            f"Không tìm thấy file: {file_path}"
        )

    df = pd.read_csv(file_path)

    required_columns = [
        "split",
        "samples",
        "accuracy",
        "f1_class_0",
        "f1_class_1",
        "macro_f1",
        "weighted_f1"
    ]

    missing = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"{filename} thiếu các cột: {missing}"
        )

    df = df[required_columns].copy()
    df.insert(0, "model", model_name)

    all_results.append(df)

# Ghép kết quả
comparison = pd.concat(
    all_results,
    ignore_index=True
)

# Sắp xếp theo tập dữ liệu và mô hình
model_order = [
    "Text-only",
    "Image-only",
    "Multimodal V2"
]

comparison["model"] = pd.Categorical(
    comparison["model"],
    categories=model_order,
    ordered=True
)

split_order = ["validation", "test"]

comparison["split"] = pd.Categorical(
    comparison["split"],
    categories=split_order,
    ordered=True
)

comparison = comparison.sort_values(
    ["split", "model"]
).reset_index(drop=True)

# Lưu bảng đầy đủ
output_file = RESULT_DIR / "model_comparison.csv"

comparison.to_csv(
    output_file,
    index=False,
    encoding="utf-8-sig"
)

# In bảng kết quả
print("\nBẢNG SO SÁNH CÁC MÔ HÌNH")
print(
    comparison.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)

print("\nĐã lưu bảng so sánh tại:")
print(output_file)

# In riêng kết quả Test để tiện phân tích
print("\n" + "=" * 65)
print("SO SÁNH TRÊN TẬP TEST")
print("=" * 65)

test_results = comparison[
    comparison["split"] == "test"
].copy()

print(
    test_results.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)

# Xác định mô hình có Macro-F1 cao nhất trên Test
best_model = test_results.loc[
    test_results["macro_f1"].idxmax()
]

print("\nMô hình có Macro-F1 cao nhất trên Test:")
print(f"Mô hình: {best_model['model']}")
print(f"Macro-F1: {best_model['macro_f1']:.4f}")
