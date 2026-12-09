
import pandas as pd
from urllib.parse import urlparse

df = pd.read_csv("data/processed/cleaned_dataset.csv")
audit = pd.read_csv("results/image_url_audit.csv")

# Ghép kết quả kiểm tra URL vào dữ liệu
df = df.merge(
    audit[["image", "status", "http_status"]],
    on="image",
    how="left"
)

df["status"] = df["status"].fillna("UNKNOWN")

print("=" * 65)
print("1. KHẢ NĂNG TẢI ẢNH THEO NHÃN")
print("=" * 65)

label_status = pd.crosstab(
    df["reliability"],
    df["status"]
)

print(label_status.to_string())

print("\nTỷ lệ ảnh hợp lệ theo nhãn (%):")
print(
    (label_status.div(label_status.sum(axis=1), axis=0) * 100)
    .round(2)
    .to_string()
)

print("\n" + "=" * 65)
print("2. TỶ LỆ GIỮ LẠI THEO NHÃN")
print("=" * 65)

for label in sorted(df["reliability"].dropna().unique()):
    group = df[df["reliability"] == label]
    valid = (group["status"] == "OK").sum()

    print(
        f"Nhãn {label}: {valid}/{len(group)} "
        f"({valid / len(group) * 100:.2f}%)"
    )

print("\n" + "=" * 65)
print("3. CÁC TÊN MIỀN CÓ NHIỀU URL ẢNH LỖI")
print("=" * 65)

failed = df[df["status"] == "FAILED"].copy()

failed["domain"] = failed["image"].apply(
    lambda x: urlparse(str(x)).netloc
)

print(
    failed.groupby("domain")
    .agg(
        so_mau=("image", "size"),
        so_url=("image", "nunique")
    )
    .sort_values("so_mau", ascending=False)
    .head(20)
    .to_string()
)

print("\n" + "=" * 65)
print("4. NGUYÊN NHÂN LỖI")
print("=" * 65)

print(
    failed["http_status"]
    .fillna("Không có mã HTTP")
    .astype(str)
    .value_counts()
    .to_string()
)
