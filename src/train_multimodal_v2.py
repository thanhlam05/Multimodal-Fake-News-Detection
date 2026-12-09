
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from scipy.sparse import csr_matrix, hstack

from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import normalize
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data" / "processed" / "common"
MODEL_DIR = ROOT / "models" / "common"
RESULT_DIR = ROOT / "results" / "common"

RESULT_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 60)
print("MULTIMODAL V2 - BALANCED FEATURE FUSION")
print("=" * 60)

# 1. Nạp TF-IDF đã huấn luyện
vectorizer = joblib.load(
    MODEL_DIR / "tfidf_vectorizer_common.pkl"
)

# 2. Nạp đặc trưng ảnh MobileNetV2
image_data = np.load(
    RESULT_DIR / "image_features_common.npz",
    allow_pickle=True
)


def load_and_fuse(split):
    df = pd.read_csv(DATA_DIR / f"{split}.csv")

    image_ids = image_data[f"{split}_ids"]
    image_features = image_data[f"{split}_features"]
    image_labels = image_data[f"{split}_labels"]

    ids = df["news_id"].to_numpy()
    labels = df["reliability"].astype(int).to_numpy()

    # Kiểm tra đồng bộ dữ liệu văn bản và ảnh
    if not np.array_equal(ids, image_ids):
        raise ValueError(f"{split}: news_id không khớp")

    if not np.array_equal(labels, image_labels):
        raise ValueError(f"{split}: nhãn không khớp")

    # Xây dựng đầu vào văn bản
    texts = (
        df["title"].fillna("").astype(str).str.strip()
        + " "
        + df["body_text"].fillna("").astype(str).str.strip()
    ).str.replace(r"\s+", " ", regex=True).str.strip()

    X_text = vectorizer.transform(texts)

    # Chuẩn hóa L2 theo từng mẫu ảnh
    # TF-IDF cũng sử dụng chuẩn hóa L2 mặc định
    X_image = normalize(
        image_features,
        norm="l2",
        axis=1
    )

    # Kết hợp hai phương thức
    X_fused = hstack(
        [X_text, csr_matrix(X_image)],
        format="csr"
    )

    print(f"\n{split.upper()}:")
    print("Text:", X_text.shape)
    print("Image:", X_image.shape)
    print("Multimodal:", X_fused.shape)

    return X_fused, labels


# 3. Chuẩn bị dữ liệu
X_train, y_train = load_and_fuse("train")
X_val, y_val = load_and_fuse("validation")
X_test, y_test = load_and_fuse("test")


# 4. Huấn luyện
model = LogisticRegression(
    max_iter=2000,
    class_weight="balanced",
    random_state=42
)

print("\nĐang huấn luyện Multimodal V2...")
model.fit(X_train, y_train)


# 5. Đánh giá
def evaluate(X, y, split):
    pred = model.predict(X)

    metrics = {
        "split": split,
        "samples": len(y),
        "accuracy": accuracy_score(y, pred),
        "precision_class_0": precision_score(
            y, pred, pos_label=0, zero_division=0
        ),
        "recall_class_0": recall_score(
            y, pred, pos_label=0, zero_division=0
        ),
        "f1_class_0": f1_score(
            y, pred, pos_label=0, zero_division=0
        ),
        "precision_class_1": precision_score(
            y, pred, pos_label=1, zero_division=0
        ),
        "recall_class_1": recall_score(
            y, pred, pos_label=1, zero_division=0
        ),
        "f1_class_1": f1_score(
            y, pred, pos_label=1, zero_division=0
        ),
        "macro_f1": f1_score(
            y, pred, average="macro", zero_division=0
        ),
        "weighted_f1": f1_score(
            y, pred, average="weighted", zero_division=0
        )
    }

    print("\n" + "=" * 60)
    print(f"KẾT QUẢ {split.upper()}")
    print("=" * 60)

    for key, value in metrics.items():
        print(
            f"{key}: {value:.4f}"
            if isinstance(value, float)
            else f"{key}: {value}"
        )

    print("\nClassification report:")
    print(classification_report(
        y,
        pred,
        labels=[0, 1],
        target_names=["Unreliable (0)", "Reliable (1)"],
        zero_division=0
    ))

    print("Confusion matrix:")
    print(confusion_matrix(y, pred, labels=[0, 1]))

    return metrics


val_metrics = evaluate(X_val, y_val, "validation")
test_metrics = evaluate(X_test, y_test, "test")


# 6. Lưu mô hình và kết quả riêng
joblib.dump(
    model,
    MODEL_DIR / "logistic_regression_multimodal_v2.pkl"
)

pd.DataFrame(
    [val_metrics, test_metrics]
).to_csv(
    RESULT_DIR / "multimodal_v2_metrics.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\nĐã lưu mô hình Multimodal V2.")
print("Kết quả:", RESULT_DIR / "multimodal_v2_metrics.csv")
