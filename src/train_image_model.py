
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import tensorflow as tf

from PIL import Image
from tensorflow.keras.applications.mobilenet_v2 import (
    MobileNetV2,
    preprocess_input
)

from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)


# ============================================================
# 1. CẤU HÌNH
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data" / "processed" / "common"
MODEL_DIR = ROOT / "models" / "common"
RESULT_DIR = ROOT / "results" / "common"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 16
RANDOM_STATE = 42

np.random.seed(RANDOM_STATE)
tf.random.set_seed(RANDOM_STATE)


# ============================================================
# 2. ĐỌC DỮ LIỆU
# ============================================================

def load_split(name):
    csv_path = DATA_DIR / f"{name}.csv"
    df = pd.read_csv(csv_path)

    required = ["news_id", "reliability", "image_path"]
    missing = [col for col in required if col not in df.columns]

    if missing:
        raise ValueError(f"{name}.csv thiếu cột: {missing}")

    if df[required].isnull().any().any():
        raise ValueError(f"{name}.csv có dữ liệu thiếu")

    labels = df["reliability"].astype(int).to_numpy()
    paths = []

    for relative_path in df["image_path"]:
        image_path = ROOT / str(relative_path)

        if not image_path.is_file():
            raise FileNotFoundError(
                f"Không tìm thấy ảnh: {image_path}"
            )

        paths.append(image_path)

    return df["news_id"].to_numpy(), paths, labels


# ============================================================
# 3. KHỞI TẠO MOBILENETV2
# ============================================================

def build_feature_extractor():
    print("\nĐang khởi tạo MobileNetV2...")

    model = MobileNetV2(
        weights="imagenet",
        include_top=False,
        pooling="avg",
        input_shape=(224, 224, 3)
    )

    model.trainable = False

    print("MobileNetV2 đã sẵn sàng.")
    print("Số chiều đặc trưng:", model.output_shape[-1])

    return model


# ============================================================
# 4. TRÍCH XUẤT ĐẶC TRƯNG ẢNH THEO TỪNG BATCH
# ============================================================

def extract_features(model, paths, split_name):
    all_features = []

    total = len(paths)

    for start in range(0, total, BATCH_SIZE):
        batch_paths = paths[start:start + BATCH_SIZE]
        images = []

        for image_path in batch_paths:
            with Image.open(image_path) as img:
                img = img.convert("RGB")
                img = img.resize(
                    IMAGE_SIZE,
                    Image.Resampling.BILINEAR
                )

                image_array = np.asarray(
                    img, dtype=np.float32
                )

                images.append(image_array)

        batch = np.stack(images, axis=0)
        batch = preprocess_input(batch)

        features = model.predict(
            batch,
            verbose=0
        )

        all_features.append(features)

        processed = min(start + BATCH_SIZE, total)

        print(
            f"\r{split_name}: "
            f"{processed}/{total} ảnh đã xử lý",
            end=""
        )

    print()

    return np.concatenate(all_features, axis=0)


# ============================================================
# 5. ĐÁNH GIÁ
# ============================================================

def evaluate_model(model, scaler, features, labels, split_name):
    scaled_features = scaler.transform(features)
    predictions = model.predict(scaled_features)

    metrics = {
        "split": split_name,
        "samples": len(labels),
        "accuracy": accuracy_score(labels, predictions),

        "precision_class_0": precision_score(
            labels, predictions,
            pos_label=0, zero_division=0
        ),
        "recall_class_0": recall_score(
            labels, predictions,
            pos_label=0, zero_division=0
        ),
        "f1_class_0": f1_score(
            labels, predictions,
            pos_label=0, zero_division=0
        ),

        "precision_class_1": precision_score(
            labels, predictions,
            pos_label=1, zero_division=0
        ),
        "recall_class_1": recall_score(
            labels, predictions,
            pos_label=1, zero_division=0
        ),
        "f1_class_1": f1_score(
            labels, predictions,
            pos_label=1, zero_division=0
        ),

        "macro_f1": f1_score(
            labels, predictions,
            average="macro", zero_division=0
        ),
        "weighted_f1": f1_score(
            labels, predictions,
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
            labels,
            predictions,
            labels=[0, 1],
            target_names=["Unreliable (0)", "Reliable (1)"],
            zero_division=0
        )
    )

    print("Confusion matrix:")
    print(confusion_matrix(labels, predictions, labels=[0, 1]))

    return metrics


# ============================================================
# 6. CHƯƠNG TRÌNH CHÍNH
# ============================================================

def main():
    print("=" * 60)
    print("HUẤN LUYỆN IMAGE-ONLY")
    print("=" * 60)

    # Đọc ba tập dữ liệu
    train_ids, train_paths, y_train = load_split("train")
    val_ids, val_paths, y_val = load_split("validation")
    test_ids, test_paths, y_test = load_split("test")

    print("\nSố lượng ảnh:")
    print("Train:", len(train_paths))
    print("Validation:", len(val_paths))
    print("Test:", len(test_paths))

    # Trích xuất đặc trưng
    feature_extractor = build_feature_extractor()

    X_train = extract_features(
        feature_extractor, train_paths, "Train"
    )

    X_val = extract_features(
        feature_extractor, val_paths, "Validation"
    )

    X_test = extract_features(
        feature_extractor, test_paths, "Test"
    )

    print("\nKích thước đặc trưng:")
    print("Train:", X_train.shape)
    print("Validation:", X_val.shape)
    print("Test:", X_test.shape)

    # Lưu đặc trưng để có thể tái sử dụng
    np.savez_compressed(
        RESULT_DIR / "image_features_common.npz",
        train_ids=train_ids,
        train_features=X_train,
        train_labels=y_train,
        validation_ids=val_ids,
        validation_features=X_val,
        validation_labels=y_val,
        test_ids=test_ids,
        test_features=X_test,
        test_labels=y_test
    )

    # Chuẩn hóa đặc trưng: chỉ fit trên Train
    scaler = StandardScaler()

    X_train_scaled = scaler.fit_transform(X_train)

    # Huấn luyện bộ phân loại chỉ từ đặc trưng ảnh
    classifier = LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        random_state=RANDOM_STATE
    )

    print("\nĐang huấn luyện Logistic Regression...")
    classifier.fit(X_train_scaled, y_train)

    # Đánh giá
    val_metrics = evaluate_model(
        classifier, scaler, X_val, y_val, "validation"
    )

    test_metrics = evaluate_model(
        classifier, scaler, X_test, y_test, "test"
    )

    # Lưu mô hình
    joblib.dump(
        scaler,
        MODEL_DIR / "image_scaler.pkl"
    )

    joblib.dump(
        classifier,
        MODEL_DIR / "logistic_regression_image.pkl"
    )

    # Lưu kết quả
    pd.DataFrame(
        [val_metrics, test_metrics]
    ).to_csv(
        RESULT_DIR / "image_common_metrics.csv",
        index=False,
        encoding="utf-8-sig"
    )

    print("\n" + "=" * 60)
    print("HOÀN THÀNH HUẤN LUYỆN IMAGE-ONLY")
    print("=" * 60)

    print("Đặc trưng ảnh:", RESULT_DIR / "image_features_common.npz")
    print("Mô hình:", MODEL_DIR / "logistic_regression_image.pkl")
    print("Scaler:", MODEL_DIR / "image_scaler.pkl")
    print("Metrics:", RESULT_DIR / "image_common_metrics.csv")


if __name__ == "__main__":
    main()
