
import pandas as pd

# Đọc dữ liệu
DATA_PATH = "data/raw/recovery-news-data.csv"
df = pd.read_csv(DATA_PATH)

print("=" * 60)
print("1. KÍCH THƯỚC DỮ LIỆU")
print("=" * 60)
print("Số bài báo:", len(df))
print("Số cột:", len(df.columns))

print("\n" + "=" * 60)
print("2. PHÂN BỐ NHÃN RELIABILITY")
print("=" * 60)
print(df["reliability"].value_counts(dropna=False))
print("\nTỷ lệ phần trăm:")
print(df["reliability"].value_counts(normalize=True, dropna=False) * 100)

print("\n" + "=" * 60)
print("3. KIỂM TRA GIÁ TRỊ THIẾU")
print("=" * 60)
print(df[["title", "body_text", "image", "reliability"]].isnull().sum())

print("\n" + "=" * 60)
print("4. KIỂM TRA BẢN GHI TRÙNG")
print("=" * 60)
print("Trùng news_id:", df["news_id"].duplicated().sum())
print("Trùng URL:", df["url"].duplicated().sum())

print("\n" + "=" * 60)
print("5. KIỂM TRA NỘI DUNG VĂN BẢN")
print("=" * 60)
print("Tiêu đề rỗng:",
      df["title"].fillna("").str.strip().eq("").sum())
print("Nội dung rỗng:",
      df["body_text"].fillna("").str.strip().eq("").sum())

print("\nĐộ dài body_text:")
print(df["body_text"].fillna("").str.len().describe())

print("\n" + "=" * 60)
print("6. KIỂM TRA ĐƯỜNG DẪN ẢNH")
print("=" * 60)
print("Có đường dẫn ảnh:", df["image"].notna().sum())
print("Thiếu đường dẫn ảnh:", df["image"].isna().sum())
print("Số URL ảnh duy nhất:", df["image"].nunique())

print("\n" + "=" * 60)
print("7. MỘT SỐ MẪU DỮ LIỆU")
print("=" * 60)
print(df[["news_id", "title", "image", "reliability"]].head(10).to_string(index=False))

print("\nHOÀN TẤT KIỂM TRA DỮ LIỆU.")
print("\n" + "=" * 60)
print("8. KIỂM TRA URL ẢNH TRÙNG")
print("=" * 60)

image_df = df[df["image"].notna()].copy()

print("Số bài có ảnh:", len(image_df))
print("Số URL ảnh duy nhất:", image_df["image"].nunique())
print("Số bản ghi dùng URL ảnh trùng:",
      image_df.duplicated(subset=["image"], keep=False).sum())

duplicate_images = image_df[
    image_df.duplicated(subset=["image"], keep=False)
].sort_values("image")

print("\nMột số URL ảnh bị trùng:")
print(
    duplicate_images[
        ["news_id", "image", "reliability"]
    ].head(20).to_string(index=False)
)

print("\nPhân bố nhãn trong các bản ghi có ảnh:")
print(image_df["reliability"].value_counts())

print("\n" + "=" * 60)
print("9. KIỂM TRA URL BÀI BÁO TRÙNG")
print("=" * 60)

duplicate_urls = df[
    df.duplicated(subset=["url"], keep=False)
].sort_values("url")

print(duplicate_urls[
    ["news_id", "url", "image", "reliability"]
].to_string(index=False))