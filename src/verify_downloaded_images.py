
from pathlib import Path
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
COMMON_DIR = ROOT / "data" / "processed" / "common"

SPLITS = ["train", "validation", "test"]


def main():
    print("=" * 65)
    print("KIỂM TRA ẢNH ĐÃ TẢI VỀ")
    print("=" * 65)

    total_rows = 0
    total_valid = 0
    all_paths = set()
    errors = []

    for split in SPLITS:
        csv_path = COMMON_DIR / f"{split}.csv"
        df = pd.read_csv(csv_path)

        if "image_path" not in df.columns:
            raise ValueError(f"{split}.csv thiếu cột image_path")

        valid_count = 0

        for index, relative_path in df["image_path"].items():
            total_rows += 1

            if pd.isna(relative_path):
                errors.append((split, index, "Thiếu image_path"))
                continue

            image_path = ROOT / str(relative_path)

            if not image_path.is_file():
                errors.append((split, index, "Không tìm thấy file"))
                continue

            try:
                with Image.open(image_path) as img:
                    img.verify()

                valid_count += 1
                total_valid += 1
                all_paths.add(str(image_path.resolve()))

            except Exception as e:
                errors.append((split, index, str(e)))

        print(
            f"{split}: {len(df)} mẫu"
            f" | Ảnh đọc được: {valid_count}"
            f" | Lỗi: {len(df) - valid_count}"
        )

    print("\n" + "=" * 65)
    print("TỔNG KẾT")
    print("=" * 65)
    print(f"Tổng số bản ghi: {total_rows}")
    print(f"Bản ghi có ảnh đọc được: {total_valid}")
    print(f"Bản ghi có lỗi ảnh: {len(errors)}")
    print(f"Số file ảnh duy nhất được sử dụng: {len(all_paths)}")

    if errors:
        error_df = pd.DataFrame(
            errors,
            columns=["split", "row_index", "error"]
        )
        output = ROOT / "results" / "image_verification_errors.csv"
        error_df.to_csv(output, index=False, encoding="utf-8-sig")
        print(f"Chi tiết lỗi: {output}")

    print("=" * 65)


if __name__ == "__main__":
    main()
