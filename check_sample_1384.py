
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from scipy.sparse import csr_matrix, hstack
from sklearn.preprocessing import normalize


ROOT = Path(__file__).resolve().parent

DATA_DIR = ROOT / "data" / "processed" / "common"
MODEL_DIR = ROOT / "models" / "common"
RESULT_DIR = ROOT / "results" / "common"

NEWS_ID = 1384


# 1. Nạp dữ liệu và mô hình đã lưu
df = pd.read_csv(DATA_DIR / "test.csv")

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


# 2. Tìm mẫu news_id = 1384
indices = np.where(
    df["news_id"].astype(str).to_numpy() == str(NEWS_ID)
)[0]

if len(indices) == 0:
    raise ValueError(f"Không tìm thấy news_id = {NEWS_ID}")

idx = int(indices[0])

row = df.iloc[idx]

print("=" * 60)
print("KIỂM TRA MẪU NEWS_ID =", NEWS_ID)
print("=" * 60)

print("Tiêu đề:", row["title"])
print("Nhãn thực tế:", int(row["reliability"]))
print("Đường dẫn ảnh:", row["image_path"])


# 3. Kiểm tra đặc trưng ảnh có đúng thứ tự không
image_ids = image_data["test_ids"]

if not np.array_equal(
    df["news_id"].to_numpy(),
    image_ids
):
    raise ValueError(
        "news_id trong test.csv và image_features_common.npz không khớp"
    )

image_features = image_data["test_features"]

# Lấy đặc trưng ảnh đã trích xuất trong thực nghiệm
X_image = image_features[idx:idx + 1]


# 4. Tiền xử lý văn bản giống train_multimodal_v2.py
text = (
    df["title"].fillna("").astype(str).str.strip()
    + " "
    + df["body_text"].fillna("").astype(str).str.strip()
).str.replace(
    r"\s+", " ", regex=True
).str.strip()

X_text = vectorizer.transform([text.iloc[idx]])


# 5. Chuẩn hóa và ghép đặc trưng
X_image_normalized = normalize(
    X_image,
    norm="l2",
    axis=1
)

X_fused = hstack(
    [X_text, csr_matrix(X_image_normalized)],
    format="csr"
)


# 6. Dự đoán trực tiếp
prediction = int(model.predict(X_fused)[0])

probabilities = model.predict_proba(X_fused)[0]

print("\n" + "=" * 60)
print("KẾT QUẢ DỰ ĐOÁN TRỰC TIẾP")
print("=" * 60)

print("Nhãn thực tế:", int(row["reliability"]))
print("Nhãn dự đoán:", prediction)

for label, probability in zip(
    model.classes_,
    probabilities
):
    print(
        f"Xác suất lớp {label}: {probability * 100:.2f}%"
    )

print("\nKích thước TF-IDF:", X_text.shape)
print("Kích thước đặc trưng ảnh:", X_image.shape)
print("Kích thước Multimodal:", X_fused.shape)

if prediction == int(row["reliability"]):
    print("\nKẾT LUẬN: Dự đoán đúng.")
else:
    print("\nKẾT LUẬN: Mô hình dự đoán sai mẫu này.")
