
import os
import re
import pandas as pd

INPUT_DIR = "data/processed"
OUTPUT_DIR = "data/processed"

os.makedirs(OUTPUT_DIR, exist_ok=True)

def clean_text(text):
    """Làm sạch văn bản cơ bản, giữ nguyên nội dung ngôn ngữ."""
    if pd.isna(text):
        return ""

    text = str(text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


for split in ["train", "validation", "test"]:

    input_path = os.path.join(
        INPUT_DIR, f"{split}.csv"
    )

    df = pd.read_csv(input_path)

    # Kết hợp tiêu đề và nội dung bài báo
    df["title_clean"] = df["title"].apply(clean_text)
    df["body_clean"] = df["body_text"].apply(clean_text)

    df["text"] = (
        df["title_clean"] + " " + df["body_clean"]
    ).str.strip()

    # Lưu dữ liệu đã xử lý
    output_path = os.path.join(
        OUTPUT_DIR, f"{split}_text.csv"
    )

    df.to_csv(output_path, index=False)

    print(f"\n{split.upper()}")
    print("Số bài:", len(df))
    print("Số văn bản rỗng:", df["text"].eq("").sum())
    print("Đã lưu:", output_path)

print("\nHOÀN TẤT CHUẨN BỊ VĂN BẢN.")
