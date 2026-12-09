"""Tiện ích dùng chung: nạp dữ liệu ReCOVery, tái lập phép chia gốc, chỉ số."""
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import accuracy_score, f1_score, recall_score, precision_score, roc_auc_score

CSV = "data/raw/recovery-news-data.csv"
TFIDF_KW = dict(max_features=10000, ngram_range=(1, 2), min_df=2, max_df=0.95,
                sublinear_tf=True, stop_words="english")

def load_clean(path=CSV):
    """Làm sạch như prepare_and_split.py: bỏ nhóm URL trùng, bỏ URL ảnh thiếu."""
    d = pd.read_csv(path)
    d = d[~d.url.duplicated(keep=False)]
    d = d[d.image.notna() & (d.image.astype(str).str.strip() != "")].reset_index(drop=True)
    d["title"] = d.title.fillna(""); d["body_text"] = d.body_text.fillna("")
    d["text"] = (d.title + " " + d.body_text).str.split().str.join(" ")
    return d

def original_split(d):
    """StratifiedGroupKFold 20 fold, nhóm theo URL ảnh; fold 0-2 test, 3-5 val, 6-19 train."""
    sg = StratifiedGroupKFold(n_splits=20, shuffle=True, random_state=42)
    fold = np.full(len(d), -1)
    for i, (_, te) in enumerate(sg.split(d, d.reliability, groups=d.image)):
        fold[te] = i
    return np.where(fold < 3, "test", np.where(fold < 6, "val", "train"))

def metrics(y, pred, score=None):
    out = dict(acc=accuracy_score(y, pred),
               macro_f1=f1_score(y, pred, average="macro"),
               f1_0=f1_score(y, pred, pos_label=0),
               rec_0=recall_score(y, pred, pos_label=0),
               prec_0=precision_score(y, pred, pos_label=0, zero_division=0))
    if score is not None and len(set(y)) == 2:
        out["auc"] = roc_auc_score(y, score)
    return out

def wilson(k, n, z=1.96):
    """Khoảng tin cậy Wilson 95% cho tỷ lệ k/n."""
    if n == 0: return (np.nan, np.nan)
    p = k / n; den = 1 + z*z/n
    c = (p + z*z/(2*n)) / den
    h = z*np.sqrt(p*(1-p)/n + z*z/(4*n*n)) / den
    return (c-h, c+h)
