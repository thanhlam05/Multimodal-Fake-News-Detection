# Multimodal Fake News Detection

## 1. Tóm tắt tiểu luận
Dự án nghiên cứu và xây dựng hệ thống **phát hiện tin giả đa phương thức (Multimodal Fake News Detection)** kết hợp thông tin văn bản và hình ảnh trên bộ dữ liệu tin tức **ReCOVery** (`data/recovery-news-data.csv`).

* **Mục tiêu:** Đánh giá và so sánh hiệu quả phân loại tin thật/tin giả giữa các mô hình chỉ dùng văn bản, chỉ dùng hình ảnh và mô hình đa phương thức, đồng thời kiểm chứng tính ổn định và khả năng tái lập kết quả thực nghiệm.
* **Phương pháp chia dữ liệu:** Sử dụng `StratifiedGroupKFold` (20 folds, `random_state=42`, nhóm theo URL ảnh) thông qua `common.py` để tái lập chính xác phép chia dữ liệu gốc (các tập mẫu tương ứng `463/946`, `100/203`, `99/204`) và tránh rò rỉ dữ liệu giữa các tập.
* **Thực nghiệm & đánh giá:** Bao gồm pipeline huấn luyện gốc (`prepare_and_split.py`, `train_*.py`), các kịch bản thực nghiệm bổ sung (`src/exp_text_extra.py`, `src/exp_multimodal_extra.py`), đánh giá tập kiểm tra (`evaluate_test_predictions.py`), kiểm tra mẫu cụ thể (`check_sample_1384.py`) và tổng hợp kết quả trong thư mục `results/`.

---

## 2. Cấu trúc thư mục dự án
```text
Multimodal-Fake-News-Detection/
├── data/                # Dữ liệu gốc (recovery-news-data.csv), dữ liệu xử lý & ảnh
├── models/              # Mô hình đã huấn luyện / checkpoints
├── results/             # Kết quả thực nghiệm, bảng tổng hợp, biểu đồ
├── src/                 # Mã nguồn xử lý dữ liệu, huấn luyện và thực nghiệm bổ sung
├── app.py               # Ứng dụng web demo / giao diện suy luận
├── check_sample_1384.py # Script kiểm tra chi tiết mẫu 1384
├── evaluate_test_predictions.py # Script đánh giá dự đoán trên tập test
├── requirements.txt     # Danh sách thư viện phụ thuộc
└── README.md
