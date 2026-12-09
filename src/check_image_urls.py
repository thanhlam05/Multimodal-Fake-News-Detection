
import pandas as pd
import requests
from io import BytesIO
from PIL import Image

df = pd.read_csv("data/processed/train.csv")

print("Tổng số mẫu Train:", len(df))
print("Số URL ảnh:", df["image"].notna().sum())

session = requests.Session()
session.headers.update({
    "User-Agent": "Mozilla/5.0"
})

success = 0
failed = 0

print("\nKIỂM TRA 10 URL ẢNH ĐẦU TIÊN")
print("=" * 60)

for index, url in enumerate(df["image"].dropna().head(10), start=1):
    try:
        response = session.get(
            url,
            timeout=15
        )
        response.raise_for_status()

        img = Image.open(BytesIO(response.content))
        img.verify()

        print(f"{index}. OK | {img.format} | {url[:100]}")
        success += 1

    except Exception as e:
        print(f"{index}. FAILED | {type(e).__name__}: {e}")
        failed += 1

print("\n" + "=" * 60)
print("TỔNG KẾT")
print("Tải và đọc ảnh thành công:", success)
print("Thất bại:", failed)
