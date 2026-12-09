
import pandas as pd
from pathlib import Path

DATA_DIR = Path("data/processed/common")

for split in ["train", "validation", "test"]:
    file_path = DATA_DIR / f"{split}.csv"

    df = pd.read_csv(file_path)

    print("\n" + "=" * 60)
    print(f"TẬP DỮ LIỆU: {split.upper()}")
    print("=" * 60)

    print("Số dòng:", len(df))
    print("Tên các cột:")
    print(df.columns.tolist())

    required_columns = [
        "title",
        "body_text",
        "reliability",
        "image_path"
    ]

    print("\nKiểm tra các cột cần thiết:")

    for column in required_columns:
        print(
            f"{column}:",
            "CÓ" if column in df.columns else "KHÔNG CÓ"
        )

    available_columns = [
        column for column in required_columns
        if column in df.columns
    ]

    print("\nHai bản ghi mẫu:")
    print(
        df[available_columns]
        .head(2)
        .to_string(index=False)
    )
