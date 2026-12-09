
import os
import joblib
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

# =====================================================
# 1. ĐƯỜNG DẪN DỮ LIỆU
# =====================================================

DATA_DIR = "data/processed"
MODEL_DIR = "models"
RESULT_DIR = "results"

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(RESULT_DIR, exist_ok=True)

train_df = pd.read_csv(
    os.path.join(DATA_DIR, "train_text.csv")
)

val_df = pd.read_csv(
    os.path.join(DATA_DIR, "validation_text.csv")
)

test_df = pd.read_csv(
    os.path.join(DATA_DIR, "test_text.csv")
)

X_train = train_df["text"].fillna("")
y_train = train_df["reliability"]

X_val = val_df["text"].fillna("")
y_val = val_df["reliability"]

X_test = test_df["text"].fillna("")
y_test = test_df["reliability"]

# =====================================================
# 2. TRÍCH XUẤT ĐẶC TRƯNG TF-IDF
# =====================================================

print("=" * 60)
print("1. TRÍCH XUẤT ĐẶC TRƯNG TF-IDF")
print("=" * 60)

vectorizer = TfidfVectorizer(
    max_features=10000,
    ngram_range=(1, 2),
    max_df=0.95,
    min_df=2,
    sublinear_tf=True,
    stop_words="english",
    dtype="float32"
)

X_train_tfidf = vectorizer.fit_transform(X_train)
X_val_tfidf = vectorizer.transform(X_val)
X_test_tfidf = vectorizer.transform(X_test)

print("Kích thước Train:", X_train_tfidf.shape)
print("Kích thước Validation:", X_val_tfidf.shape)
print("Kích thước Test:", X_test_tfidf.shape)

# =====================================================
# 3. HUẤN LUYỆN LOGISTIC REGRESSION
# =====================================================

print("\n" + "=" * 60)
print("2. HUẤN LUYỆN LOGISTIC REGRESSION")
print("=" * 60)

model = LogisticRegression(
    max_iter=1000,
    class_weight="balanced",
    random_state=42
)

model.fit(X_train_tfidf, y_train)

print("Hoàn tất huấn luyện.")

# =====================================================
# 4. ĐÁNH GIÁ TRÊN VALIDATION
# =====================================================

print("\n" + "=" * 60)
print("3. ĐÁNH GIÁ TRÊN VALIDATION")
print("=" * 60)

val_pred = model.predict(X_val_tfidf)

print("Accuracy:", accuracy_score(y_val, val_pred))
print("Precision:", precision_score(y_val, val_pred, zero_division=0))
print("Recall:", recall_score(y_val, val_pred, zero_division=0))
print("F1-score:", f1_score(y_val, val_pred, zero_division=0))

# =====================================================
# 5. ĐÁNH GIÁ TRÊN TEST
# =====================================================

print("\n" + "=" * 60)
print("4. ĐÁNH GIÁ TRÊN TEST")
print("=" * 60)

test_pred = model.predict(X_test_tfidf)

accuracy = accuracy_score(y_test, test_pred)
precision = precision_score(y_test, test_pred, zero_division=0)
recall = recall_score(y_test, test_pred, zero_division=0)
f1 = f1_score(y_test, test_pred, zero_division=0)

print("Accuracy:", accuracy)
print("Precision:", precision)
print("Recall:", recall)
print("F1-score:", f1)

print("\nClassification Report:")
print(classification_report(
    y_test,
    test_pred,
    zero_division=0
))

print("Confusion Matrix:")
print(confusion_matrix(y_test, test_pred))

# =====================================================
# 6. LƯU MÔ HÌNH VÀ KẾT QUẢ
# =====================================================

joblib.dump(
    vectorizer,
    os.path.join(MODEL_DIR, "tfidf_vectorizer.pkl")
)

joblib.dump(
    model,
    os.path.join(MODEL_DIR, "logistic_regression_text.pkl")
)

metrics = pd.DataFrame([{
    "model": "TF-IDF + Logistic Regression",
    "accuracy": accuracy,
    "precision": precision,
    "recall": recall,
    "f1_score": f1
}])

metrics.to_csv(
    os.path.join(RESULT_DIR, "text_model_metrics.csv"),
    index=False
)

print("\nĐã lưu mô hình tại thư mục models/")
print("Đã lưu kết quả tại results/text_model_metrics.csv")
print("\nHOÀN TẤT THỰC NGHIỆM TEXT-ONLY.")
