
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from scipy.sparse import csr_matrix, hstack
from sklearn.preprocessing import normalize
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    f1_score
)


ROOT = Path(__file__).resolve().parent

DATA_DIR = ROOT / "data" / "processed" / "common"
MODEL_DIR = ROOT / "models" / "common"
RESULT_DIR = ROOT / "results" / "common"

# 1. Đọc tập test
df = pd.read_csv(DATA_DIR / "test.csv")

# 2. Nạp mô hình và dữ liệu đặc trưng
vectorizer = joblib.load(
    MODEL_DIR / "tfidf_vectorizer_common.pkl"
)

model = joblib.load(
    MODEL_DIR / "logistic_regression_multimodal_v2.pkl"
)

image_data = np.load(
    RESULT_DIR / "image_features_common.npz",
    allow_pickle=True
)

image_ids = image_data["test_ids"]
image_features = image_data["test_features"]
image_labels = image_data["test_labels"]

# 3. Kiểm tra đồng bộ dữ liệu
if not np.array_equal(df["news_id"].to_numpy(), image_ids):
    raise ValueError("news_id không khớp giữa CSV và đặc trưng ảnh.")

y_true = df["reliability"].astype(int).to_numpy()

if not np.array_equal(y_true, image_labels):
    raise ValueError("Nhãn CSV và nhãn trong file đặc trưng ảnh không khớp.")

# 4. Tiền xử lý văn bản giống quá trình huấn luyện
texts = (
    df["title"].fillna("").astype(str).str.strip()
    + " "
    + df["body_text"].fillna("").astype(str).str.strip()
).str.replace(r"\s+", " ", regex=True).str.strip()

X_text = vectorizer.transform(texts)

# 5. Chuẩn hóa ảnh và ghép đặc trưng
X_image = normalize(
    image_features,
    norm="l2",
    axis=1
)

X_fused = hstack(
    [X_text, csr_matrix(X_image)],
    format="csr"
)

# 6. Dự đoán toàn bộ tập test
y_pred = model.predict(X_fused)
probabilities = model.predict_proba(X_fused)

classes = list(model.classes_)

prob_class_0 = probabilities[:, classes.index(0)]
prob_class_1 = probabilities[:, classes.index(1)]

# 7. Tạo bảng kết quả
results = pd.DataFrame({
    "news_id": df["news_id"],
    "title": df["title"],
    "reliability_actual": y_true,
    "reliability_predicted": y_pred,
    "probability_class_0": prob_class_0,
    "probability_class_1": prob_class_1,
    "correct": y_true == y_pred,
    "image_path": df["image_path"]
})

# 8. Lưu toàn bộ kết quả
all_path = RESULT_DIR / "multimodal_v2_test_predictions.csv"

results.to_csv(
    all_path,
    index=False,
    encoding="utf-8-sig"
)

# 9. Lọc những mẫu dự đoán sai
errors = results[results["correct"] == False].copy()

error_path = RESULT_DIR / "multimodal_v2_test_errors.csv"

errors.to_csv(
    error_path,
    index=False,
    encoding="utf-8-sig"
)

# 10. Thống kê kết quả
print("\n" + "=" * 60)
print("ĐÁNH GIÁ MULTIMODAL V2 - TOÀN BỘ TEST")
print("=" * 60)

print("Số mẫu:", len(y_true))
print("Accuracy:", round(accuracy_score(y_true, y_pred), 4))
print("Macro-F1:", round(
    f1_score(y_true, y_pred, average="macro"), 4
))

print("\nConfusion matrix:")
print(confusion_matrix(y_true, y_pred, labels=[0, 1]))

print("\nClassification report:")
print(classification_report(
    y_true,
    y_pred,
    labels=[0, 1],
    target_names=["Unreliable (0)", "Reliable (1)"],
    zero_division=0
))

print("\nSố mẫu dự đoán sai:", len(errors))

print("\nSố mẫu lớp 0 bị dự đoán thành 1:",
      len(results[
          (results["reliability_actual"] == 0)
          & (results["reliability_predicted"] == 1)
      ]))

print("\nSố mẫu lớp 1 bị dự đoán thành 0:",
      len(results[
          (results["reliability_actual"] == 1)
          & (results["reliability_predicted"] == 0)
      ]))

print("\nĐã lưu:")
print(all_path)
print(error_path)
