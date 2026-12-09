
import os
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

# =====================================================
# 1. ĐỌC DỮ LIỆU GỐC
# =====================================================

DATA_PATH = "data/raw/recovery-news-data.csv"
OUTPUT_DIR = "data/processed"

os.makedirs(OUTPUT_DIR, exist_ok=True)

df = pd.read_csv(DATA_PATH)

print("=" * 65)
print("1. DỮ LIỆU BAN ĐẦU")
print("=" * 65)
print("Số bài báo:", len(df))

# =====================================================
# 2. LOẠI CÁC BẢN GHI TRÙNG URL BÀI BÁO
# =====================================================

duplicate_url_mask = df.duplicated(
    subset=["url"],
    keep=False
)

duplicate_url_count = duplicate_url_mask.sum()

print("\nSố bản ghi thuộc nhóm URL trùng:",
      duplicate_url_count)

df = df.loc[~duplicate_url_mask].copy()

# =====================================================
# 3. LOẠI BÀI BÁO THIẾU ẢNH
# =====================================================

df["image"] = df["image"].astype("string").str.strip()

missing_image_mask = (
    df["image"].isna() |
    df["image"].eq("")
)

print("Số bài thiếu ảnh:", missing_image_mask.sum())

df = df.loc[~missing_image_mask].copy()

# =====================================================
# 4. XỬ LÝ TIÊU ĐỀ THIẾU
# =====================================================

df["title"] = df["title"].fillna("").astype(str)

df["body_text"] = df["body_text"].fillna("").astype(str)

print("Số tiêu đề rỗng sau xử lý:",
      df["title"].str.strip().eq("").sum())

# =====================================================
# 5. KIỂM TRA DỮ LIỆU SAU LÀM SẠCH
# =====================================================

df = df.reset_index(drop=True)

print("\n" + "=" * 65)
print("2. DỮ LIỆU SAU LÀM SẠCH")
print("=" * 65)

print("Tổng số bài:", len(df))
print("\nPhân bố nhãn:")
print(df["reliability"].value_counts().sort_index())

print("\nSố URL ảnh duy nhất:", df["image"].nunique())

# =====================================================
# 6. CHIA DỮ LIỆU THEO NHÓM ẢNH
# =====================================================

X = df.drop(columns=["reliability"])
y = df["reliability"]
groups = df["image"]

splitter = StratifiedGroupKFold(
    n_splits=20,
    shuffle=True,
    random_state=42
)

fold_indices = {}

for fold, (_, test_idx) in enumerate(
    splitter.split(X, y, groups)
):
    fold_indices[fold] = test_idx

# 3 folds = khoảng 15% test
test_idx = np.concatenate([
    fold_indices[i] for i in range(3)
])

# 3 folds tiếp theo = khoảng 15% validation
val_idx = np.concatenate([
    fold_indices[i] for i in range(3, 6)
])

# 14 folds còn lại = khoảng 70% train
train_idx = np.concatenate([
    fold_indices[i] for i in range(6, 20)
])

train_df = df.iloc[train_idx].copy()
val_df = df.iloc[val_idx].copy()
test_df = df.iloc[test_idx].copy()

# =====================================================
# 7. LƯU CÁC TẬP DỮ LIỆU
# =====================================================

train_df.to_csv(
    os.path.join(OUTPUT_DIR, "train.csv"),
    index=False
)

val_df.to_csv(
    os.path.join(OUTPUT_DIR, "validation.csv"),
    index=False
)

test_df.to_csv(
    os.path.join(OUTPUT_DIR, "test.csv"),
    index=False
)

df.to_csv(
    os.path.join(OUTPUT_DIR, "cleaned_dataset.csv"),
    index=False
)

# =====================================================
# 8. BÁO CÁO KẾT QUẢ CHIA
# =====================================================

print("\n" + "=" * 65)
print("3. KẾT QUẢ CHIA DỮ LIỆU")
print("=" * 65)

total = len(df)

for name, part in [
    ("Train", train_df),
    ("Validation", val_df),
    ("Test", test_df)
]:
    print(f"\n{name}:")
    print("Số bài:", len(part))
    print("Tỷ lệ: {:.2f}%".format(len(part) / total * 100))
    print("Phân bố nhãn:")
    print(part["reliability"].value_counts().sort_index())

# =====================================================
# 9. KIỂM TRA RÒ RỈ ẢNH GIỮA CÁC TẬP
# =====================================================

train_images = set(train_df["image"])
val_images = set(val_df["image"])
test_images = set(test_df["image"])

print("\n" + "=" * 65)
print("4. KIỂM TRA RÒ RỈ DỮ LIỆU")
print("=" * 65)

print("Ảnh trùng Train - Validation:",
      len(train_images & val_images))

print("Ảnh trùng Train - Test:",
      len(train_images & test_images))

print("Ảnh trùng Validation - Test:",
      len(val_images & test_images))

print("\nTổng số bài đã chia:",
      len(train_df) + len(val_df) + len(test_df))

print("\nĐÃ HOÀN TẤT CHIA DỮ LIỆU.")
