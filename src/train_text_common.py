
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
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


def load_split(name):
    path = DATA_DIR / f"{name}.csv"
    df = pd.read_csv(path)

    required = ["title", "body_text", "reliability"]

    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"{name}.csv thiếu cột: {missing}")

    if df[required].isnull().any().any():
        raise ValueError(
            f"{name}.csv có giá trị thiếu trong các cột cần thiết"
        )

    # Kết hợp tiêu đề và nội dung bài viết
    title = df["title"].astype(str).str.strip()
    body = df["body_text"].astype(str).str.strip()

    text = (title + " " + body).str.replace(
        r"\s+", " ", regex=True
    ).str.strip()

    labels = df["reliability"].astype(int)

    if not set(labels.unique()).issubset({0, 1}):
        raise ValueError(f"Nhãn không hợp lệ trong tập {name}")

    return text, labels


def evaluate_model(model, X, y, split_name):
    predictions = model.predict(X)

    metrics = {
        "split": split_name,
        "samples": len(y),
        "accuracy": accuracy_score(y, predictions),
        "precision_class_0": precision_score(
            y, predictions, pos_label=0, zero_division=0
        ),
        "recall_class_0": recall_score(
            y, predictions, pos_label=0, zero_division=0
        ),
        "f1_class_0": f1_score(
            y, predictions, pos_label=0, zero_division=0
        ),
        "precision_class_1": precision_score(
            y, predictions, pos_label=1, zero_division=0
        ),
        "recall_class_1": recall_score(
            y, predictions, pos_label=1, zero_division=0
        ),
        "f1_class_1": f1_score(
            y, predictions, pos_label=1, zero_division=0
        ),
        "macro_f1": f1_score(
            y, predictions, average="macro", zero_division=0
        ),
        "weighted_f1": f1_score(
            y, predictions, average="weighted", zero_division=0
        )
    }

    print(f"\n{'=' * 60}")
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
            target_names=["Unreliable (0)", "Reliable (1)"],
            zero_division=0
        )
    )

    print("Confusion matrix:")
    print(confusion_matrix(y, predictions, labels=[0, 1]))

    return metrics


def main():
    print("=" * 60)
    print("HUẤN LUYỆN TEXT-ONLY TRÊN TẬP DỮ LIỆU CHUNG")
    print("=" * 60)

    # 1. Đọc dữ liệu
    X_train_text, y_train = load_split("train")
    X_val_text, y_val = load_split("validation")
    X_test_text, y_test = load_split("test")

    print("\nSố lượng mẫu:")
    print("Train:", len(y_train))
    print("Validation:", len(y_val))
    print("Test:", len(y_test))

    print("\nPhân bố nhãn:")
    for name, labels in [
        ("Train", y_train),
        ("Validation", y_val),
        ("Test", y_test)
    ]:
        print(f"\n{name}:")
        print(labels.value_counts().sort_index().to_dict())

    # 2. Vector hóa văn bản
    vectorizer = TfidfVectorizer(
        max_features=10000,
        ngram_range=(1, 2),
        max_df=0.95,
        min_df=2,
        sublinear_tf=True,
        stop_words="english"
    )

    X_train = vectorizer.fit_transform(X_train_text)
    X_val = vectorizer.transform(X_val_text)
    X_test = vectorizer.transform(X_test_text)

    print("\nKích thước ma trận TF-IDF:")
    print("Train:", X_train.shape)
    print("Validation:", X_val.shape)
    print("Test:", X_test.shape)

    # 3. Huấn luyện mô hình
    model = LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=42
    )

    print("\nĐang huấn luyện Logistic Regression...")
    model.fit(X_train, y_train)

    # 4. Đánh giá
    val_metrics = evaluate_model(
        model, X_val, y_val, "validation"
    )

    test_metrics = evaluate_model(
        model, X_test, y_test, "test"
    )

    # 5. Lưu mô hình
    joblib.dump(
        vectorizer,
        MODEL_DIR / "tfidf_vectorizer_common.pkl"
    )

    joblib.dump(
        model,
        MODEL_DIR / "logistic_regression_text_common.pkl"
    )

    # 6. Lưu kết quả
    metrics_df = pd.DataFrame([
        val_metrics,
        test_metrics
    ])

    metrics_df.to_csv(
        RESULT_DIR / "text_common_metrics.csv",
        index=False,
        encoding="utf-8-sig"
    )

    print("\n" + "=" * 60)
    print("HOÀN THÀNH HUẤN LUYỆN TEXT-ONLY")
    print("=" * 60)
    print("Đã lưu vectorizer:", MODEL_DIR)
    print("Đã lưu mô hình:", MODEL_DIR)
    print("Đã lưu kết quả:", RESULT_DIR / "text_common_metrics.csv")


if __name__ == "__main__":
    main()
