
import os
import pandas as pd
import requests

from io import BytesIO
from PIL import Image
from concurrent.futures import ThreadPoolExecutor, as_completed

DATA_PATH = "data/processed/cleaned_dataset.csv"
OUTPUT_PATH = "results/image_url_audit.csv"

os.makedirs("results", exist_ok=True)

df = pd.read_csv(DATA_PATH)

# Chỉ kiểm tra các URL không rỗng và không trùng lặp
urls = df["image"].dropna().astype(str).unique().tolist()

print("Tổng số mẫu:", len(df))
print("Số URL ảnh duy nhất cần kiểm tra:", len(urls))
print("\nĐang kiểm tra ảnh, vui lòng chờ...")

def check_image(url):
    try:
        response = requests.get(
            url,
            headers={"User-Agent": "Mozilla/5.0"},
            timeout=15
        )
        response.raise_for_status()

        img = Image.open(BytesIO(response.content))
        img.verify()

        return {
            "image": url,
            "status": "OK",
            "http_status": response.status_code,
            "format": img.format,
            "error": ""
        }

    except requests.exceptions.HTTPError as e:
        return {
            "image": url,
            "status": "FAILED",
            "http_status": e.response.status_code if e.response is not None else "",
            "format": "",
            "error": str(e)[:300]
        }

    except Exception as e:
        return {
            "image": url,
            "status": "FAILED",
            "http_status": "",
            "format": "",
            "error": str(e)[:300]
        }

results = []

with ThreadPoolExecutor(max_workers=8) as executor:
    futures = [executor.submit(check_image, url) for url in urls]

    for i, future in enumerate(as_completed(futures), start=1):
        results.append(future.result())

        if i % 100 == 0 or i == len(futures):
            print(f"Đã kiểm tra: {i}/{len(futures)}")

audit_df = pd.DataFrame(results)
audit_df.to_csv(OUTPUT_PATH, index=False, encoding="utf-8-sig")

success = (audit_df["status"] == "OK").sum()
failed = (audit_df["status"] == "FAILED").sum()

print("\n" + "=" * 55)
print("KẾT QUẢ KIỂM TRA TOÀN BỘ URL ẢNH")
print("=" * 55)
print("Tổng URL duy nhất:", len(audit_df))
print("Ảnh đọc được:", success)
print("Ảnh lỗi:", failed)
print("Tỷ lệ ảnh đọc được: {:.2f}%".format(
    success / len(audit_df) * 100 if len(audit_df) else 0
))

print("\nPhân loại lỗi:")
print(
    audit_df[audit_df["status"] == "FAILED"]["http_status"]
    .replace("", "Lỗi khác")
    .value_counts()
    .to_string()
)

print("\nĐã lưu báo cáo:", OUTPUT_PATH)
