"""Thực nghiệm bổ sung cho nhánh văn bản (không cần tải ảnh).

S1  Rò rỉ nhà xuất bản: tỷ lệ mẫu test có nhà xuất bản đã thấy ở train.
S2  Text-only trên phép chia gốc (tập con 'có URL ảnh', 2.015 bài) - đối chiếu báo cáo.
S3  Text-only với chia theo NHÀ XUẤT BẢN (GroupKFold) - kiểm tra tổng quát hoá sang nguồn mới.
S4  Lặp lại 5 seed x 5 fold (StratifiedGroupKFold theo URL ảnh) -> trung bình, độ lệch chuẩn.
S5  Điều chỉnh ngưỡng trên validation (tối đa Macro-F1) rồi áp lên test.
S6  Đối chứng 'chỉ tên nhà xuất bản' để đo mức độ nhãn là nhãn nguồn.
"""
import json, numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold, GroupKFold
from common import *

def fit_text(tr_text, y, te_text):
    v = TfidfVectorizer(**TFIDF_KW); Xtr = v.fit_transform(tr_text); Xte = v.transform(te_text)
    m = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42).fit(Xtr, y)
    return m.predict(Xte), m.predict_proba(Xte)[:, 1], m

d = load_clean(); d["split"] = original_split(d)
R = {}
tr, va, te = (d[d.split == s] for s in ("train", "val", "test"))

# S1
seen = te.publisher.isin(set(tr.publisher))
R["S1"] = dict(n_publishers=int(d.publisher.nunique()), test_publishers=int(te.publisher.nunique()),
               test_rows_seen_publisher=int(seen.sum()), test_rows=len(te),
               class0_seen=float(te[te.reliability == 0].publisher.isin(set(tr.publisher)).mean()),
               mixed_label_publishers=int((d.groupby("publisher").reliability.nunique() > 1).sum()))

# S2
p, s, _ = fit_text(tr.text, tr.reliability, te.text); R["S2_test"] = metrics(te.reliability, p, s)
p, s, _ = fit_text(tr.text, tr.reliability, va.text); R["S2_val"] = metrics(va.reliability, p, s)

# S3: chia theo nhà xuất bản, 5 fold, không nhà xuất bản nào xuất hiện ở cả train và test
rows = []
for k, (a, b) in enumerate(GroupKFold(n_splits=5).split(d, d.reliability, groups=d.publisher)):
    p, s, _ = fit_text(d.text.iloc[a], d.reliability.iloc[a], d.text.iloc[b])
    m = metrics(d.reliability.iloc[b], p, s); m["fold"] = k; m["n_test"] = len(b)
    m["n_class0_test"] = int((d.reliability.iloc[b] == 0).sum()); rows.append(m)
G = pd.DataFrame(rows); G.to_csv("results/text_publisher_grouped_folds.csv", index=False)
R["S3_mean"] = G.drop(columns=["fold"]).mean().to_dict(); R["S3_std"] = G.drop(columns=["fold"]).std().to_dict()

# S3b: pooled predictions of grouped CV (recall lớp 0 gộp)
pp = np.zeros(len(d), int); ps = np.zeros(len(d))
for a, b in GroupKFold(n_splits=5).split(d, d.reliability, groups=d.publisher):
    pp[b], ps[b], _ = fit_text(d.text.iloc[a], d.reliability.iloc[a], d.text.iloc[b])
R["S3_pooled"] = metrics(d.reliability, pp, ps)
R["S3_pooled_recall0_ci"] = [float(x) for x in wilson(int(((pp == 0) & (d.reliability == 0)).sum()), int((d.reliability == 0).sum()))]

# S4: 5 seed x 5 fold theo URL ảnh
rows = []
for seed in range(5):
    for k, (a, b) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(d, d.reliability, groups=d.image)):
        p, s, _ = fit_text(d.text.iloc[a], d.reliability.iloc[a], d.text.iloc[b])
        m = metrics(d.reliability.iloc[b], p, s); m.update(seed=seed, fold=k); rows.append(m)
S = pd.DataFrame(rows); S.to_csv("results/text_repeated_cv.csv", index=False)
R["S4_mean"] = S.drop(columns=["seed", "fold"]).mean().to_dict(); R["S4_std"] = S.drop(columns=["seed", "fold"]).std().to_dict()

# S5: ngưỡng chọn trên validation
_, sv, m = fit_text(tr.text, tr.reliability, va.text)
_, st, _ = fit_text(tr.text, tr.reliability, te.text)
best = max(np.arange(0.30, 0.91, 0.01), key=lambda t: metrics(va.reliability, (sv >= t).astype(int))["macro_f1"])
R["S5_threshold"] = float(best); R["S5_test_at_best"] = metrics(te.reliability, (st >= best).astype(int), st)
R["S5_test_at_0.5"] = metrics(te.reliability, (st >= .5).astype(int), st)
from sklearn.metrics import fbeta_score
f2 = lambda y, p: fbeta_score(y, p, beta=2, pos_label=0)   # ưu tiên Recall lớp 0
best2 = max(np.arange(0.30, 0.91, 0.01), key=lambda t: f2(va.reliability, (sv >= t).astype(int)))
R["S5b_threshold_F2_class0"] = float(best2); R["S5b_test"] = metrics(te.reliability, (st >= best2).astype(int), st)

# S6: chỉ tên nhà xuất bản (one-hot)
from sklearn.feature_extraction.text import CountVectorizer
cv = CountVectorizer(lowercase=False, token_pattern=r".+"); Xp = cv.fit_transform(tr.publisher.astype(str))
mp = LogisticRegression(max_iter=1000, class_weight="balanced").fit(Xp, tr.reliability)
pt = mp.predict(cv.transform(te.publisher.astype(str)))
R["S6_publisher_only_test"] = metrics(te.reliability, pt)

# S7: đặc trưng TF-IDF có trọng số lớn nhất (mô hình fit trên train gốc)
v = TfidfVectorizer(**TFIDF_KW); Xt = v.fit_transform(tr.text)
mm = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42).fit(Xt, tr.reliability)
fn = np.array(v.get_feature_names_out()); o = np.argsort(mm.coef_[0])
pd.DataFrame({"class0_terms": fn[o[:25]], "w0": mm.coef_[0][o[:25]],
              "class1_terms": fn[o[::-1][:25]], "w1": mm.coef_[0][o[::-1][:25]]}).to_csv("results/top_features.csv", index=False)
R["n_class0_publishers"] = int((d.groupby("publisher").reliability.mean() == 0).sum())
R["n_class1_publishers"] = int((d.groupby("publisher").reliability.mean() == 1).sum())

json.dump(R, open("results/text_extra_summary.json", "w"), indent=2, default=float)
f = lambda m: f"Acc={m['acc']:.4f} MacroF1={m['macro_f1']:.4f} Rec0={m['rec_0']:.4f} Prec0={m['prec_0']:.4f}" + (f" AUC={m['auc']:.4f}" if 'auc' in m else "")
print("S1 publisher:", R["S1"])
print("S2 test(303):", f(R["S2_test"])); print("S2 val(303):", f(R["S2_val"]))
print("S3 grouped mean:", f(R["S3_mean"])); print("S3 grouped std :", f(R["S3_std"]))
print("S3 pooled      :", f(R["S3_pooled"]), "CI Rec0:", [round(x, 4) for x in R["S3_pooled_recall0_ci"]])
print("S4 5x5 mean    :", f(R["S4_mean"])); print("S4 5x5 std     :", f(R["S4_std"]))
print("S5 thr(MacroF1)=%.2f:" % R["S5_threshold"], f(R["S5_test_at_best"]))
print("S5b thr(F2,c0)=%.2f:" % R["S5b_threshold_F2_class0"], f(R["S5b_test"]))
print("S6 publisher-only:", f(R["S6_publisher_only_test"]))
print("Publisher lop 0/lop 1:", R["n_class0_publishers"], R["n_class1_publishers"])
