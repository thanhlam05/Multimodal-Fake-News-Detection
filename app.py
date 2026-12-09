
from pathlib import Path

import joblib
import numpy as np
import re
import streamlit as st
import tensorflow as tf

from PIL import Image
from scipy.sparse import csr_matrix, hstack

from sklearn.preprocessing import normalize
from tensorflow.keras.applications.mobilenet_v2 import (
    MobileNetV2,
    preprocess_input
)


# ============================================================
# 1. CẤU HÌNH
# ============================================================

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models" / "common"

IMAGE_SIZE = (224, 224)

st.set_page_config(
    page_title="Phát hiện tin giả đa phương thức",
    page_icon="🔎",
    layout="centered"
)


# ============================================================
# 2. TẢI MÔ HÌNH ĐÃ HUẤN LUYỆN
# ============================================================

@st.cache_resource
def load_models():

    text_vectorizer = joblib.load(
        MODEL_DIR / "tfidf_vectorizer_common.pkl"
    )

    text_model = joblib.load(
        MODEL_DIR / "logistic_regression_text_common.pkl"
    )

    image_scaler = joblib.load(
        MODEL_DIR / "image_scaler.pkl"
    )

    image_model = joblib.load(
        MODEL_DIR / "logistic_regression_image.pkl"
    )

    multimodal_model = joblib.load(
        MODEL_DIR / "logistic_regression_multimodal_v2.pkl"
    )

    feature_extractor = MobileNetV2(
        weights="imagenet",
        include_top=False,
        pooling="avg",
        input_shape=(224, 224, 3)
    )

    feature_extractor.trainable = False

    return (
        text_vectorizer,
        text_model,
        image_scaler,
        image_model,
        multimodal_model,
        feature_extractor
    )


# ============================================================
# 3. TIỀN XỬ LÝ VĂN BẢN
# ============================================================

def preprocess_text(title, body):

    text = f"{title} {body}"

    text = str(text).strip()
    text = re.sub(r"\s+", " ", text)

    return text


# ============================================================
# 4. TRÍCH XUẤT ĐẶC TRƯNG ẢNH
# ============================================================

def extract_image_features(uploaded_file, feature_extractor):

    image = Image.open(uploaded_file).convert("RGB")

    image = image.resize(
        IMAGE_SIZE,
        Image.Resampling.BILINEAR
    )

    image_array = np.asarray(
        image,
        dtype=np.float32
    )

    batch = np.expand_dims(image_array, axis=0)

    batch = preprocess_input(batch)

    features = feature_extractor.predict(
        batch,
        verbose=0
    )

    return features


# ============================================================
# 5. HIỂN THỊ KẾT QUẢ
# ============================================================

def display_result(model, features):

    prediction = int(model.predict(features)[0])

    st.subheader("Kết quả dự đoán")

    if prediction == 1:
        st.success(
            "Dự đoán: Nguồn tin đáng tin cậy (Reliable - 1)"
        )
    else:
        st.warning(
            "Dự đoán: Nguồn tin không đáng tin cậy "
            "(Unreliable - 0)"
        )

    if hasattr(model, "predict_proba"):

        probabilities = model.predict_proba(features)[0]

        classes = list(model.classes_)

        probability_unreliable = probabilities[
            classes.index(0)
        ]

        probability_reliable = probabilities[
            classes.index(1)
        ]

        st.write("Điểm xác suất do mô hình ước lượng:")

        st.write(
            f"Không đáng tin cậy: "
            f"{probability_unreliable * 100:.2f}%"
        )

        st.progress(float(probability_unreliable))

        st.write(
            f"Đáng tin cậy: "
            f"{probability_reliable * 100:.2f}%"
        )

        st.progress(float(probability_reliable))

    st.caption(
        "Lưu ý: Kết quả phản ánh dự đoán theo nhãn reliability "
        "của bộ dữ liệu ReCOVery, không phải xác minh chắc chắn "
        "nội dung bài viết là thật hay giả."
    )


# ============================================================
# 6. GIAO DIỆN WEB
# ============================================================

st.title("🔎 Phát hiện tin giả đa phương thức")

st.write(
    "Hệ thống sử dụng các mô hình học máy để phân tích "
    "văn bản, hình ảnh hoặc kết hợp cả hai."
)

st.info(
    "Chọn phương thức phân tích phù hợp với dữ liệu đầu vào."
)

mode = st.selectbox(
    "Phương thức phân tích",
    [
        "Text-only – Chỉ văn bản",
        "Image-only – Chỉ hình ảnh",
        "Multimodal – Văn bản và hình ảnh"
    ]
)

title = ""
body = ""
uploaded_image = None

if mode in [
    "Text-only – Chỉ văn bản",
    "Multimodal – Văn bản và hình ảnh"
]:

    st.subheader("Thông tin văn bản")

    title = st.text_input(
        "Tiêu đề bài viết"
    )

    body = st.text_area(
        "Nội dung bài viết",
        height=180
    )

if mode in [
    "Image-only – Chỉ hình ảnh",
    "Multimodal – Văn bản và hình ảnh"
]:

    st.subheader("Hình ảnh bài viết")

    uploaded_image = st.file_uploader(
        "Tải ảnh lên",
        type=["png", "jpg", "jpeg"]
    )

    if uploaded_image is not None:
       st.image(
         uploaded_image,
         caption="Ảnh đầu vào",
         width=400
)


# ============================================================
# 7. THỰC HIỆN DỰ ĐOÁN
# ============================================================

if st.button("Phân tích", type="primary"):

    need_text = mode in [
        "Text-only – Chỉ văn bản",
        "Multimodal – Văn bản và hình ảnh"
    ]

    need_image = mode in [
        "Image-only – Chỉ hình ảnh",
        "Multimodal – Văn bản và hình ảnh"
    ]

    if need_text and not (title.strip() or body.strip()):

        st.error("Vui lòng nhập tiêu đề hoặc nội dung bài viết.")

    elif need_image and uploaded_image is None:

        st.error("Vui lòng tải lên hình ảnh.")

    else:

        try:

            with st.spinner("Đang tải mô hình và phân tích..."):

                (
                    text_vectorizer,
                    text_model,
                    image_scaler,
                    image_model,
                    multimodal_model,
                    feature_extractor
                ) = load_models()

                if mode == "Text-only – Chỉ văn bản":

                    text = preprocess_text(title, body)

                    X_text = text_vectorizer.transform([text])

                    display_result(
                        text_model,
                        X_text
                    )

                elif mode == "Image-only – Chỉ hình ảnh":

                    X_image = extract_image_features(
                        uploaded_image,
                        feature_extractor
                    )

                    X_image_scaled = image_scaler.transform(
                        X_image
                    )

                    display_result(
                        image_model,
                        X_image_scaled
                    )

                else:

                    text = preprocess_text(title, body)

                    X_text = text_vectorizer.transform([text])

                    X_image = extract_image_features(
                        uploaded_image,
                        feature_extractor
                    )

                    X_image_normalized = normalize(
                        X_image,
                        norm="l2",
                        axis=1
                    )

                    X_image_sparse = csr_matrix(
                        X_image_normalized
                    )

                    X_multimodal = hstack(
                        [X_text, X_image_sparse],
                        format="csr"
                    )

                    display_result(
                        multimodal_model,
                        X_multimodal
                    )

        except Exception as error:

            st.error(
                f"Đã xảy ra lỗi khi phân tích: {error}"
            )
