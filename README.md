# Multimodal Fake News Detection

## 1. Tóm tắt tiểu luận
Dự án nghiên cứu **phát hiện tin giả đa phương thức (Multimodal Fake News Detection)** kết hợp văn bản và hình ảnh trên bộ dữ liệu **ReCOVery** (`data/recovery-news-data.csv`).

* **Phương pháp chia dữ liệu:** `common.py` dựng lại đúng phép chia gốc bằng `StratifiedGroupKFold` (20 fold, seed `42`, nhóm theo URL ảnh), tạo ra các tập với tỉ lệ/số lượng mẫu `463/946`, `100/203`, `99/204`.
* **Thành phần dự án:** Bao gồm mã nguồn gốc (`prepare_and_split.py`, `train_*.py`, `app.py`, `check_sample_1384.py`, `evaluate_test_predictions.py`...), cùng các script thực nghiệm bổ sung trong `src/` và kết quả lưu tại `results/`.

---

## 2. Cấu trúc thư mục
* `data/` — Lưu dữ liệu gốc (`recovery-news-data.csv`), dữ liệu chung (`data/common/common_dataset.csv`) và ảnh/dữ liệu xử lý.
* `models/` — Lưu mô hình đã huấn luyện / checkpoint.
* `results/` — Lưu kết quả thực nghiệm và bảng/biểu đồ tổng hợp.
* `src/` — Mã nguồn xử lý, huấn luyện và các script thực nghiệm bổ sung.
* `app.py` — Ứng dụng web demo của dự án.
* `check_sample_1384.py` — Script kiểm tra mẫu cụ thể (sample 1384).
* `evaluate_test_predictions.py` — Script đánh giá dự đoán trên tập kiểm tra.
* `requirements.txt` — Các thư viện cần cài đặt.

---

## 3. Hướng dẫn chạy web
1. Đặt file dữ liệu ReCOVery tại `data/recovery-news-data.csv` và chạy các lệnh từ **thư mục gốc dự án**.
2. Cài đặt môi trường và thư viện:
   ```powershell
   pip install -r requirements.txt
