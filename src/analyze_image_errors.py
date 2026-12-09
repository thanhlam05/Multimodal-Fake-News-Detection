
import pandas as pd
from urllib.parse import urlparse

df = pd.read_csv("data/processed/cleaned_dataset.csv")
audit = pd.read_csv("results/image_url_audit.csv")

df = df.merge(
    audit[["image", "status", "http_status", "error"]],
    on="image",
    how="left"
)

failed = df[df["status"] == "FAILED"].copy()

failed["domain"] = failed["image"].apply(
    lambda x: urlparse(str(x)).netloc
)

print("=" * 65)
print("1. LỖI THEO NHÃN VÀ MÃ HTTP")
print("=" * 65)

print(pd.crosstab(
    failed["reliability"],
    failed["http_status"].fillna("Không có mã HTTP")
).to_string())

print("\n" + "=" * 65)
print("2. CHI TIẾT CÁC LỖI KHÔNG CÓ MÃ HTTP")
print("=" * 65)

no_http = failed[failed["http_status"].isna()]

print("Số mẫu:", len(no_http))
print("\nCác loại lỗi:")
print(
    no_http["error"]
    .fillna("Không có thông tin lỗi")
    .value_counts()
    .head(20)
    .to_string()
)

print("\nMột số URL lỗi:")
print(
    no_http[["reliability", "domain", "error"]]
    .head(15)
    .to_string(index=False)
)

print("\n" + "=" * 65)
print("3. CÁC TÊN MIỀN LỖI 403 THEO NHÃN")
print("=" * 65)

error_403 = failed[
    failed["http_status"].astype(str).str.startswith("403")
]

print(
    error_403.groupby(["domain", "reliability"])
    .size()
    .unstack(fill_value=0)
    .sort_values(by=list(
        error_403["reliability"].dropna().unique()
    ), ascending=False)
    .head(20)
    .to_string()
)

print("\nHOÀN TẤT PHÂN TÍCH LỖI.")
