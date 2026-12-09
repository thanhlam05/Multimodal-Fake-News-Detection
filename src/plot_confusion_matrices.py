
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.sparse import csr_matrix, hstack
from sklearn.preprocessing import normalize
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data" / "processed" / "common"
MODEL_DIR = ROOT / "models" / "common"
RESULT_DIR = ROOT / "results" / "common"

# Đọc tập Test chung
df = pd.read_csv(DATA_DIR / "test.csv")

y_test = df["reliability"].astype(int).to_numpy()

# Đọc đặc trưng ảnh đã trích xuất
image_data = np.load(
    RESULT_DIR / "image_features_common.npz",
    allow_pickle=True
)

image_ids = image_data["test_ids"]
image_features = image_data["test_features"]
image_labels = image_data["test_labels"]

if not np.array_equal(df["news_id"].to_numpy(), image_ids):
    raise ValueError("news_id không khớp giữa CSV và đặc trưng ảnh")

if not np.array_equal(y_test, image_labels):
    raise ValueError("Nhãn không khớp giữa CSV và đặc trưng ảnh")

# Chuẩn bị văn bản
texts = (
    df["title"].fillna("").astype(str).str.strip()
    + " "
    + df["body_text"].fillna("").astype(str).str.strip()
).str.replace(r"\s+", " ", regex=True).str.strip()

# Nạp TF-IDF vectorizer
vectorizer = joblib.load(
    MODEL_DIR / "tfidf_vectorizer_common.pkl"
)

X_text = vectorizer.transform(texts)

# 1. Text-only
text_model = joblib.load(
    MODEL_DIR / "logistic_regression_text_common.pkl"
)

pred_text = text_model.predict(X_text)

# 2. Image-only
image_scaler = joblib.load(
    MODEL_DIR / "image_scaler.pkl"
)

image_model = joblib.load(
    MODEL_DIR / "logistic_regression_image.pkl"
)

X_image_scaled = image_scaler.transform(image_features)
pred_image = image_model.predict(X_image_scaled)

# 3. Multimodal V2
multimodal_model = joblib.load(
    MODEL_DIR / "logistic_regression_multimodal_v2.pkl"
)

X_image_normalized = normalize(
    image_features,
    norm="l2",
    axis=1
)

X_multimodal = hstack(
    [X_text, csr_matrix(X_image_normalized)],
    format="csr"
)

pred_multimodal = multimodal_model.predict(X_multimodal)

# Ma trận nhầm lẫn
predictions = {
    "Text-only": pred_text,
    "Image-only": pred_image,
    "Multimodal V2": pred_multimodal
}

fig, axes = plt.subplots(1, 3, figsize=(15, 5))

for ax, (model_name, predictions_model) in zip(
    axes, predictions.items()
):
    cm = confusion_matrix(
        y_test,
        predictions_model,
        labels=[0, 1]
    )

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["Unreliable (0)", "Reliable (1)"]
    )

    display.plot(
        ax=ax,
        cmap="Blues",
        colorbar=False,
        values_format="d"
    )

    ax.set_title(model_name)

    print(f"\n{model_name}")
    print(cm)

plt.suptitle(
    "Confusion Matrices on Test Set",
    fontsize=15
)

plt.tight_layout()

output_path = RESULT_DIR / "confusion_matrices_test.png"

plt.savefig(
    output_path,
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("\nĐã lưu ma trận nhầm lẫn tại:")
print(output_path)
