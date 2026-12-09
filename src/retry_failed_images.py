
import os
import time
import pandas as pd
import requests

from io import BytesIO
from PIL import Image
from concurrent.futures import ThreadPoolExecutor, as_completed

AUDIT_PATH = "results/image_url_audit.csv"
OUTPUT_PATH = "results/image_retry_audit.csv"

audit = pd.read_csv(AUDIT_PATH)

# Chỉ thử lại lỗi có khả năng tạm thời
retry_codes = [429, 521, 526, 530]

candidates = audit[
    (audit["status"] == "FAILED")
    & (
        audit["http_status"].isin(retry_codes)
        | audit["http_status"].isna()
    )
].copy()

# Không thử lại lỗi SSL chứng chỉ
candidates = candidates[
    ~candidates["error"].astype(str).str.contains(
        "CERTIFICATE_VERIFY_FAILED",
        case=False,
        na=False
    )
]

candidates = candidates.drop_duplicates("image")

print("Số URL cần thử lại:", len(candidates))

def retry_image(row):
    url = row["image"]

    for attempt in range(1, 3):
        try:
            response = requests.get(
                url,
                headers={"User-Agent": "Mozilla/5.0"},
                timeout=20
            )
            response.raise_for_status()

            img = Image.open(BytesIO(response.content))
            img.verify()

            return {
                "image": url,
                "retry_status": "OK",
                "http_status": response.status_code,
                "format": img.format,
                "error": "",
                "attempts": attempt
            }

        except Exception as e:
            error = str(e)

            # Chờ lâu hơn nếu máy chủ giới hạn truy cập
            time.sleep(3 * attempt)

    return {
        "image": url,
        "retry_status": "FAILED",
        "http_status": (
            response.status_code
            if "response" in locals()
            else ""
        ),
        "format": "",
        "error": error[:300],
        "attempts": 2
    }

results = []

with ThreadPoolExecutor(max_workers=3) as executor:
    futures = [
        executor.submit(retry_image, row)
        for _, row in candidates.iterrows()
    ]

    for i, future in enumerate(as_completed(futures), start=1):
        results.append(future.result())

        if i % 50 == 0 or i == len(futures):
            print(f"Đã thử lại: {i}/{len(futures)}")

result_df = pd.DataFrame(results)
result_df.to_csv(
    OUTPUT_PATH,
    index=False,
    encoding="utf-8-sig"
)

if len(result_df):
    success = (result_df["retry_status"] == "OK").sum()
    failed = (result_df["retry_status"] == "FAILED").sum()
else:
    success = 0
    failed = 0

print("\n" + "=" * 55)
print("KẾT QUẢ THỬ TẢI LẠI")
print("=" * 55)
print("Tổng URL thử lại:", len(result_df))
print("Khôi phục thành công:", success)
print("Vẫn thất bại:", failed)
print("Báo cáo:", OUTPUT_PATH)
