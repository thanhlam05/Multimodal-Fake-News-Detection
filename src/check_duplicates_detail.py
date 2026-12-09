import pandas as pd

DATA_PATH = "data/raw/recovery-news-data.csv"

df = pd.read_csv(DATA_PATH)

# 1. Kiểm tra hai bản ghi trùng URL bài báo
print("=" * 70)
print("1. CHI TIẾT BẢN GHI TRÙNG URL BÀI BÁO")
print("=" * 70)

duplicate_urls = df[
    df.duplicated(subset=["url"], keep=False)
].sort_values("url")

columns = [
    "news_id",
    "url",
    "publisher",
    "title",
    "image",
    "reliability"
]

print(duplicate_urls[columns].to_string(index=False))

# 2. Kiểm tra nhóm URL ảnh trùng
print("\n" + "=" * 70)
print("2. THỐNG KÊ CÁC NHÓM URL ẢNH TRÙNG")
print("=" * 70)

image_df = df[df["image"].notna()].copy()

image_groups = image_df.groupby("image").agg(
    so_bai=("news_id", "count"),
    so_nhan=("reliability", "nunique"),
    cac_nhan=("reliability", lambda x: sorted(x.unique().tolist()))
)

duplicate_groups = image_groups[image_groups["so_bai"] > 1]

print("Số nhóm ảnh bị trùng:", len(duplicate_groups))
print("Số bài thuộc các nhóm ảnh trùng:",
      duplicate_groups["so_bai"].sum())
print("Số nhóm ảnh có nhãn mâu thuẫn:",
      (duplicate_groups["so_nhan"] > 1).sum())

print("\nPhân bố số bài trong nhóm ảnh trùng:")
print(duplicate_groups["so_bai"].value_counts().sort_index())

# 3. Hiển thị các nhóm ảnh trùng nhãn
print("\n" + "=" * 70)
print("3. CÁC NHÓM ẢNH TRÙNG NHƯNG KHÁC NHÃN")
print("=" * 70)

conflict_images = duplicate_groups[
    duplicate_groups["so_nhan"] > 1
].index

conflict_records = image_df[
    image_df["image"].isin(conflict_images)
].sort_values(["image", "news_id"])

print(
    conflict_records[
        ["news_id", "title", "image", "reliability"]
    ].to_string(index=False)
)

print("\nHOÀN TẤT KIỂM TRA CHI TIẾT.")