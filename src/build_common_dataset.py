
import os
import pandas as pd

os.makedirs("data/processed/common", exist_ok=True)

# Đọc dữ liệu và kết quả kiểm tra URL
audit = pd.read_csv("results/image_url_audit.csv")
audit = audit[["image", "status"]].drop_duplicates("image")

# Đọc ba tập dữ liệu ban đầu
files = {
    "train": "data/processed/train.csv",
    "validation": "data/processed/validation.csv",
    "test": "data/processed/test.csv"
}

summary = []

for split_name, file_path in files.items():
    df = pd.read_csv(file_path)

    # Đối chiếu URL ảnh với kết quả kiểm tra
    df = df.merge(audit, on="image", how="left")

    # Chỉ giữ các mẫu có ảnh đọc được
    valid_df = df[df["status"] == "OK"].copy()

    # Lưu tập dữ liệu chung
    output_path = (
        f"data/processed/common/{split_name}.csv"
    )
    valid_df.to_csv(
        output_path,
        index=False,
        encoding="utf-8-sig"
    )

    summary.append({
        "split": split_name,
        "original": len(df),
        "valid_image": len(valid_df),
        "removed": len(df) - len(valid_df),
        "label_0": (valid_df["reliability"] == 0).sum(),
        "label_1": (valid_df["reliability"] == 1).sum()
    })

summary_df = pd.DataFrame(summary)

print("=" * 65)
print("THỐNG KÊ TẬP DỮ LIỆU CHUNG CÓ ẢNH HỢP LỆ")
print("=" * 65)
print(summary_df.to_string(index=False))

print("\nTỔNG CỘNG")
print("Số mẫu ban đầu:", summary_df["original"].sum())
print("Số mẫu có ảnh hợp lệ:", summary_df["valid_image"].sum())
print("Số mẫu bị loại:", summary_df["removed"].sum())

total = summary_df["original"].sum()
valid = summary_df["valid_image"].sum()

print(
    "Tỷ lệ mẫu có ảnh hợp lệ: {:.2f}%".format(
        valid / total * 100 if total else 0
    )
)

print("\nĐã lưu các tập dữ liệu tại:")
print("data/processed/common/")
