
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from io import BytesIO
import hashlib

import pandas as pd
import requests
from PIL import Image


# Thư mục gốc dự án
ROOT = Path(__file__).resolve().parents[1]

AUDIT_FILE = ROOT / "results" / "image_url_audit.csv"
IMAGE_DIR = ROOT / "data" / "images"
COMMON_DIR = ROOT / "data" / "processed" / "common"

SPLITS = ["train", "validation", "test"]

MAX_WORKERS = 5
TIMEOUT = 25

IMAGE_DIR.mkdir(parents=True, exist_ok=True)


def get_extension(image_format):
    """Chuyển định dạng ảnh thành phần mở rộng."""
    formats = {
        "JPEG": ".jpg",
        "JPG": ".jpg",
        "PNG": ".png",
        "WEBP": ".webp",
        "GIF": ".gif",
        "BMP": ".bmp",
    }
    return formats.get(image_format.upper(), ".img")


def download_one(url):
    """Tải một ảnh và kiểm tra ảnh có đọc được bằng Pillow không."""
    try:
        response = requests.get(
            url,
            timeout=TIMEOUT,
            headers={
                "User-Agent": "Mozilla/5.0"
            }
        )
        response.raise_for_status()

        image_bytes = response.content

        # Kiểm tra dữ liệu ảnh
        with Image.open(BytesIO(image_bytes)) as img:
            img.verify()
            image_format = img.format

        if not image_format:
            return url, None, "Không xác định được định dạng ảnh"

        # Tạo tên file duy nhất theo URL
        filename_hash = hashlib.sha256(
            url.encode("utf-8")
        ).hexdigest()

        extension = get_extension(image_format)
        filename = filename_hash + extension

        output_path = IMAGE_DIR / filename
        output_path.write_bytes(image_bytes)

        return url, output_path, None

    except Exception as e:
        return url, None, str(e)


def main():
    print("=" * 65)
    print("TẢI ẢNH HỢP LỆ VỀ MÁY")
    print("=" * 65)

    # 1. Đọc báo cáo kiểm tra URL ảnh
    if not AUDIT_FILE.exists():
        raise FileNotFoundError(
            f"Không tìm thấy file: {AUDIT_FILE}"
        )

    audit = pd.read_csv(AUDIT_FILE)

    required_audit_columns = {"image", "status"}
    if not required_audit_columns.issubset(audit.columns):
        raise ValueError(
            f"File audit thiếu cột: "
            f"{required_audit_columns - set(audit.columns)}"
        )

    valid_urls = (
        audit.loc[
            (audit["status"] == "OK")
            & audit["image"].notna(),
            "image"
        ]
        .astype(str)
        .drop_duplicates()
        .tolist()
    )

    print(f"Số URL ảnh hợp lệ theo audit: {len(valid_urls)}")

    # 2. Tải ảnh
    url_to_path = {}
    failed = []

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = {
            executor.submit(download_one, url): url
            for url in valid_urls
        }

        completed = 0

        for future in as_completed(futures):
            url, path, error = future.result()
            completed += 1

            if path is not None:
                url_to_path[url] = path
            else:
                failed.append({
                    "image": url,
                    "error": error
                })

            if completed % 100 == 0 or completed == len(valid_urls):
                print(
                    f"Đã xử lý: {completed}/{len(valid_urls)}"
                    f" | Thành công: {len(url_to_path)}"
                    f" | Thất bại: {len(failed)}"
                )

    # 3. Gắn đường dẫn ảnh vào các tập common
    print("\nĐANG CẬP NHẬT CÁC FILE CSV")

    for split in SPLITS:
        csv_path = COMMON_DIR / f"{split}.csv"

        if not csv_path.exists():
            raise FileNotFoundError(
                f"Không tìm thấy: {csv_path}"
            )

        df = pd.read_csv(csv_path)

        if "image" not in df.columns:
            raise ValueError(
                f"{split}.csv không có cột image"
            )

        df["image_path"] = df["image"].map(
            lambda url: (
                str(url_to_path[url].relative_to(ROOT))
                if isinstance(url, str) and url in url_to_path
                else None
            )
        )

        df.to_csv(csv_path, index=False, encoding="utf-8-sig")

        print(
            f"{split}: {len(df)} mẫu"
            f" | Có file ảnh: {df['image_path'].notna().sum()}"
            f" | Thiếu file ảnh: {df['image_path'].isna().sum()}"
        )

    # 4. Lưu báo cáo tải ảnh
    if failed:
        failed_df = pd.DataFrame(failed)
        failed_df.to_csv(
            ROOT / "results" / "image_download_failures.csv",
            index=False,
            encoding="utf-8-sig"
        )

    print("\n" + "=" * 65)
    print("KẾT QUẢ TẢI ẢNH")
    print("=" * 65)
    print(f"Tổng URL hợp lệ ban đầu: {len(valid_urls)}")
    print(f"Tải thành công: {len(url_to_path)}")
    print(f"Tải thất bại: {len(failed)}")
    print(f"Thư mục lưu ảnh: {IMAGE_DIR}")
    print("=" * 65)


if __name__ == "__main__":
    main()
