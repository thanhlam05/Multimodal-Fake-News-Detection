import pypandoc

readme = r"""# Multimodal Fake News Detection

## 1. Tóm tắt tiểu luận

Dự án nghiên cứu **phát hiện tin giả đa phương thức (Multimodal Fake News Detection)** bằng cách kết hợp thông tin từ văn bản và hình ảnh trên bộ dữ liệu **ReCOVery**, sử dụng file dữ liệu chính `data/recovery-news-data.csv`.

### Phương pháp chia dữ liệu

File `common.py` tái tạo phép chia dữ liệu gốc bằng `StratifiedGroupKFold` với các tham số:

- Số fold: `20`
- Random seed: `42`
- Nhóm dữ liệu: URL ảnh
- Số lượng mẫu theo các tập: `463/946`, `100/203`, `99/204`

### Các thành phần chính

- Mã nguồn chính: `prepare_and_split.py`, `train_*.py`, `app.py`, `check_sample_1384.py`, `evaluate_test_predictions.py` và các file liên quan.
- `src/`: chứa các kịch bản xử lý, huấn luyện và thực nghiệm bổ sung.
- `models/`: lưu mô hình đã huấn luyện và checkpoint.
- `results/`: lưu kết quả thực nghiệm, bảng số liệu và biểu đồ.

## 2. Cấu trúc thư mục

```text
Multimodal-Fake-News-Detection/
├── data/
│   ├── recovery-news-data.csv
│   └── common/
│       └── common_dataset.csv
├── models/
├── results/
├── src/
├── app.py
├── check_sample_1384.py
├── evaluate_test_predictions.py
├── prepare_and_split.py
├── train_*.py
├── requirements.txt
└── .gitignore
```

> Cấu trúc trên thể hiện các thư mục và file chính được sử dụng trong dự án. Một số file dữ liệu, mô hình hoặc script có thể khác tùy theo phiên bản dự án.

| Thành phần | Mô tả |
|---|---|
| `data/` | Lưu dữ liệu ReCOVery, dữ liệu đa phương thức chung và các dữ liệu/ảnh liên quan. |
| `models/` | Lưu mô hình đã huấn luyện hoặc checkpoint. |
| `results/` | Lưu kết quả thực nghiệm, bảng số liệu và biểu đồ. |
| `src/` | Chứa mã nguồn xử lý, huấn luyện và các script thực nghiệm bổ sung. |
| `app.py` | Ứng dụng web demo và giao diện suy luận của dự án. |
| `check_sample_1384.py` | Script kiểm tra mẫu dữ liệu có mã `1384`. |
| `evaluate_test_predictions.py` | Script đánh giá dự đoán trên tập kiểm tra. |
| `requirements.txt` | Danh sách các thư viện Python cần cài đặt. |
| `.gitignore` | Cấu hình các file và thư mục không đưa lên Git. |

## 3. Hướng dẫn cài đặt và chạy ứng dụng web

**Lưu ý:** Thực hiện các lệnh dưới đây tại thư mục gốc của dự án `Multimodal-Fake-News-Detection`.

### Bước 1. Tạo và kích hoạt môi trường ảo

Trên Windows PowerShell:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

Nếu PowerShell không cho phép chạy script kích hoạt môi trường, có thể mở Command Prompt và sử dụng:

```cmd
venv\Scripts\activate.bat
```

### Bước 2. Cài đặt thư viện

```bash
pip install -r requirements.txt
```

### Bước 3. Chuẩn bị dữ liệu và mô hình

- Đặt file dữ liệu ReCOVery tại đường dẫn `data/recovery-news-data.csv`.
- Kiểm tra các file mô hình hoặc checkpoint cần thiết đã nằm đúng vị trí trong `models/` hoặc đúng đường dẫn được cấu hình trong `app.py`.
- Nếu ứng dụng sử dụng dữ liệu hoặc ảnh bổ sung, hãy đặt chúng theo đúng cấu trúc đường dẫn mà mã nguồn yêu cầu.

### Bước 4. Khởi chạy ứng dụng

Thử chạy từ thư mục gốc dự án:

```bash
python app.py
```

Sau khi chạy, mở địa chỉ local được hiển thị trên Terminal, thường có dạng `http://127.0.0.1:...` hoặc `http://localhost:...`, bằng trình duyệt.

**Lưu ý:** Nếu ứng dụng được xây dựng bằng Streamlit hoặc Gradio và không khởi chạy bằng `python app.py`, hãy kiểm tra phần hướng dẫn khởi chạy trong mã nguồn. Ví dụ, với Streamlit:

```bash
streamlit run app.py
```

Để dừng ứng dụng, nhấn `Ctrl + C` trong Terminal.

## 4. Hướng dẫn chạy kiểm tra và thực nghiệm

Đảm bảo đã kích hoạt môi trường ảo `venv` và đang ở thư mục gốc dự án trước khi chạy các lệnh.

### 4.1. Kiểm tra mẫu và đánh giá tập kiểm tra

```bash
python check_sample_1384.py
python evaluate_test_predictions.py
```

- `check_sample_1384.py`: kiểm tra thông tin của mẫu có mã `1384`.
- `evaluate_test_predictions.py`: thực hiện đánh giá dự đoán trên tập kiểm tra.

### 4.2. Chạy các thực nghiệm bổ sung

**Thực nghiệm văn bản**

```bash
python src/exp_text_extra.py
```

- Yêu cầu ảnh: Không.
- Trạng thái: Đã chạy.
- Kết quả: Được lưu trong thư mục `results/`.

**Thực nghiệm đa phương thức**

```bash
python src/exp_multimodal_extra.py
```

- Yêu cầu ảnh: Có.
- Trạng thái: Chưa chạy thực nghiệm trên ảnh thật; hiện mới kiểm tra khả năng chạy của script bằng đặc trưng ngẫu nhiên.
- Dữ liệu đầu vào: Cần có file `data/common/common_dataset.csv` với các cột:

```text
news_id,title,body_text,reliability,split,image_path
```

- Lưu ý: Script tự cảnh báo nếu kết quả tái lập các thực nghiệm `E1–E4` sai lệch lớn hơn `0.01` so với kết quả trong báo cáo.

## 5. Lưu ý khi sử dụng

1. Luôn chạy lệnh tại thư mục gốc dự án, trừ khi có hướng dẫn khác.
2. Kiểm tra đường dẫn dữ liệu, ảnh và mô hình trước khi chạy ứng dụng hoặc thực nghiệm.
3. Cài đặt đầy đủ thư viện trong `requirements.txt` trước khi thực thi mã nguồn.
4. Kết quả thực nghiệm phụ thuộc vào dữ liệu đầu vào và cấu hình chạy thực tế.
5. Không xem kết quả chạy thử bằng đặc trưng ngẫu nhiên là kết quả đánh giá trên ảnh thật.
"""

output_path = "/mnt/data/README.md"
pypandoc.convert_text(
    readme,
    "md",
    format="md",
    outputfile=output_path,
    extra_args=["--standalone"],
)
print(f"Đã tạo: {output_path}")
