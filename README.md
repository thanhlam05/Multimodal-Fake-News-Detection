# Code thực nghiệm bổ sung

Thư mục gốc dự án: đặt `data/recovery-news-data.csv` (ReCOVery) rồi chạy từ thư mục gốc.

| Lệnh | Cần ảnh? | Trạng thái |
|---|---|---|
| `python src/exp_text_extra.py` | Không | Đã chạy; kết quả trong `results/` |
| `python src/exp_multimodal_extra.py` | Có | **Chưa chạy trên ảnh thật** (chỉ kiểm tra chạy thông trên đặc trưng ngẫu nhiên). Cần `data/common/common_dataset.csv` gồm `news_id,title,body_text,reliability,split,image_path`. Script tự cảnh báo nếu E1-E4 tái lập lệch > 0,01 so với báo cáo. |

`common.py` dựng lại đúng phép chia gốc (StratifiedGroupKFold 20 fold, seed 42, nhóm theo URL ảnh): ra 463/946, 100/203, 99/204.
Các script `prepare_and_split.py`, `train_*.py`, `app.py`... là mã gốc của bạn, không nằm trong gói này.
