
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from scipy.sparse import csr_matrix, hstack

from sklearn.linear_model import LogisticRegression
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

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 1. NẠP CÁC MÔ HÌNH VÀ ĐẶC TRƯNG ĐÃ HUẤN LUYỆN
# ============================================================

print("=" * 60)
print("HUẤN LUYỆN MULTIMODAL")
print("=" * 60)

vectorizer = joblib.load(
    MODEL_DIR / "tfidf_vectorizer_common.pkl"
)

image_scaler = joblib.load(
    MODEL_DIR / "image_scaler.pkl"
)

image_data = np.load(
    RESULT_DIR / "image_features_common.npz",
    allow_pickle=True
)


# ============================================================
# 2. ĐỌC DỮ LIỆU VÀ KIỂM TRA ĐỒNG BỘ
# ============================================================

def load_and_fuse(split_name):
    df = pd.read_csv(DATA_DIR / f"{split_name}.csv")

    required = [
        "news_id",
        "title",
        "body_text",
        "reliability"
    ]

    missing = [
        col for col in required
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"{split_name}.csv thiếu cột: {missing}"
        )

    if df[required].isnull().any().any():
        raise ValueError(
            f"{split_name}.csv có dữ liệu thiếu"
        )

    # Đọc đặc trưng ảnh đã trích xuất
    image_ids = image_data[f"{split_name}_ids"]
    image_features = image_data[
        f"{split_name}_features"
    ]

    image_labels = image_data[
        f"{split_name}_labels"
    ]

    csv_ids = df["news_id"].to_numpy()
    csv_labels = df["reliability"].astype(int).to_numpy()

    # Kiểm tra số lượng
    if len(csv_ids) != len(image_ids):
        raise ValueError(
            f"{split_name}: số lượng news_id không khớp"
        )

    # Kiểm tra đúng thứ tự bài viết
    if not np.array_equal(csv_ids, image_ids):
        raise ValueError(
            f"{split_name}: news_id không khớp thứ tự"
        )

    # Kiểm tra nhãn
    if not np.array_equal(csv_labels, image_labels):
        raise ValueError(
            f"{split_name}: nhãn văn bản và ảnh không khớp"
        )

    # Kết hợp tiêu đề và nội dung
    title = df["title"].astype(str).str.strip()
    body = df["body_text"].astype(str).str.strip()

    texts = (title + " " + body).str.replace(
        r"\s+", " ", regex=True
    ).str.strip()

    # Vector hóa văn bản bằng TF-IDF đã fit trên Train
    X_text = vectorizer.transform(texts)

    # Chuẩn hóa đặc trưng ảnh bằng scaler đã fit trên Train
    X_image = image_scaler.transform(image_features)

    # Chuyển đặc trưng ảnh thành sparse matrix
    X_image_sparse = csr_matrix(X_image)

    # Early fusion: nối đặc trưng văn bản và ảnh
    X_multimodal = hstack(
        [X_text, X_image_sparse],
        format="csr"
    )

    print(f"\n{split_name.upper()}:")
    print("Số mẫu:", len(df))
    print("Text features:", X_text.shape)
    print("Image features:", X_image.shape)
    print("Multimodal features:", X_multimodal.shape)

    return X_multimodal, csv_labels


# ============================================================
# 3. TẠO BA TẬP DỮ LIỆU
# ============================================================

X_train, y_train = load_and_fuse("train")
X_val, y_val = load_and_fuse("validation")
X_test, y_test = load_and_fuse("test")


# ============================================================
# 4. HUẤN LUYỆN MULTIMODAL
# ============================================================

model = LogisticRegression(
    max_iter=2000,
    class_weight="balanced",
    random_state=42
)

print("\nĐang huấn luyện mô hình Multimodal...")

model.fit(X_train, y_train)


# ============================================================
# 5. ĐÁNH GIÁ
# ============================================================

def evaluate_model(model, X, y, split_name):
    predictions = model.predict(X)

    metrics = {
        "split": split_name,
        "samples": len(y),

        "accuracy": accuracy_score(y, predictions),

        "precision_class_0": precision_score(
            y, predictions,
            pos_label=0, zero_division=0
        ),

        "recall_class_0": recall_score(
            y, predictions,
            pos_label=0, zero_division=0
        ),

        "f1_class_0": f1_score(
            y, predictions,
            pos_label=0, zero_division=0
        ),

        "precision_class_1": precision_score(
            y, predictions,
            pos_label=1, zero_division=0
        ),

        "recall_class_1": recall_score(
            y, predictions,
            pos_label=1, zero_division=0
        ),

        "f1_class_1": f1_score(
            y, predictions,
            pos_label=1, zero_division=0
        ),

        "macro_f1": f1_score(
            y, predictions,
            average="macro", zero_division=0
        ),

        "weighted_f1": f1_score(
            y, predictions,
            average="weighted", zero_division=0
        )
    }

    print("\n" + "=" * 60)
    print(f"KẾT QUẢ {split_name.upper()}")
    print("=" * 60)

    for key, value in metrics.items():
        if isinstance(value, float):
            print(f"{key}: {value:.4f}")
        else:
            print(f"{key}: {value}")

    print("\nClassification report:")

    print(
        classification_report(
            y,
            predictions,
            labels=[0, 1],
            target_names=[
                "Unreliable (0)",
                "Reliable (1)"
            ],
            zero_division=0
        )
    )

    print("Confusion matrix:")

    print(
        confusion_matrix(
            y,
            predictions,
            labels=[0, 1]
        )
    )

    return metrics


val_metrics = evaluate_model(
    model, X_val, y_val, "validation"
)

test_metrics = evaluate_model(
    model, X_test, y_test, "test"
)


# ============================================================
# 6. LƯU MÔ HÌNH VÀ KẾT QUẢ
# ============================================================

joblib.dump(
    model,
    MODEL_DIR / "logistic_regression_multimodal.pkl"
)

pd.DataFrame(
    [val_metrics, test_metrics]
).to_csv(
    RESULT_DIR / "multimodal_common_metrics.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\n" + "=" * 60)
print("HOÀN THÀNH HUẤN LUYỆN MULTIMODAL")
print("=" * 60)

print(
    "Mô hình:",
    MODEL_DIR / "logistic_regression_multimodal.pkl"
)

print(
    "Kết quả:",
    RESULT_DIR / "multimodal_common_metrics.csv"
)
