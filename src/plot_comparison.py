
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULT_DIR = ROOT / "results" / "common"

# Đọc bảng kết quả đã tổng hợp
df = pd.read_csv(RESULT_DIR / "model_comparison.csv")

metrics = [
    "accuracy",
    "f1_class_0",
    "f1_class_1",
    "macro_f1"
]

metric_labels = [
    "Accuracy",
    "F1 - Unreliable",
    "F1 - Reliable",
    "Macro-F1"
]

model_order = [
    "Text-only",
    "Image-only",
    "Multimodal V2"
]

# Chỉ trực quan hóa kết quả Test
test_df = df[df["split"] == "test"].copy()
test_df["model"] = pd.Categorical(
    test_df["model"],
    categories=model_order,
    ordered=True
)
test_df = test_df.sort_values("model")

x = np.arange(len(metrics))
width = 0.24

fig, ax = plt.subplots(figsize=(11, 6))

for i, model_name in enumerate(model_order):
    row = test_df[test_df["model"] == model_name].iloc[0]

    values = [row[metric] for metric in metrics]

    bars = ax.bar(
        x + (i - 1) * width,
        values,
        width,
        label=model_name
    )

    ax.bar_label(
        bars,
        labels=[f"{v:.3f}" for v in values],
        padding=3,
        fontsize=8
    )

ax.set_title(
    "Performance Comparison of Three Models on Test Set",
    fontsize=13
)
ax.set_ylabel("Score")
ax.set_xlabel("Evaluation Metrics")
ax.set_xticks(x)
ax.set_xticklabels(metric_labels)
ax.set_ylim(0, 1.12)

ax.legend()
ax.grid(axis="y", linestyle="--", alpha=0.4)

plt.tight_layout()

output_path = RESULT_DIR / "model_comparison_test.png"
plt.savefig(output_path, dpi=300, bbox_inches="tight")
plt.show()

print("Đã lưu biểu đồ tại:")
print(output_path)
