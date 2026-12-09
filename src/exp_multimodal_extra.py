"""Thực nghiệm bổ sung cho nhánh đa phương thức (cần ảnh đã tải về máy).

Đầu vào : data/common/common_dataset.csv  gồm cột
          news_id, title, body_text, reliability, split(train|val|test), image_path
          (tập con 1.250 bài có ảnh hợp lệ, đúng phép chia gốc)
          data/recovery-news-data.csv (để lấy cột publisher theo news_id)
Bộ nhớ đệm: results/common/mobilenet_feats.npz (tự tạo nếu chưa có; cần TensorFlow)

X1  Tái lập E1-E4 và đối chiếu với báo cáo (cảnh báo nếu lệch > 0,01)
X2  Trọng số khối ảnh alpha khi ghép (chọn alpha trên validation)
X3  Late fusion: trung bình có trọng số xác suất Text-only và Image-only
X4  Bootstrap 95% CI cho Macro-F1 và chênh lệch cặp (V2 - Text-only) trên test
X5  Ngưỡng chọn trên validation (F2 của lớp 0)
X6  Đối chứng chỉ tên nhà xuất bản trên chính tập con này
"""
import os, json, argparse, numpy as np, pandas as pd
from scipy.sparse import hstack, csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, normalize
from sklearn.metrics import f1_score, fbeta_score
from common import TFIDF_KW, metrics

ap = argparse.ArgumentParser()
ap.add_argument("--common", default="data/common/common_dataset.csv")
ap.add_argument("--raw", default="data/recovery-news-data.csv")
ap.add_argument("--cache", default="results/common/mobilenet_feats.npz")
ap.add_argument("--boot", type=int, default=2000)
a = ap.parse_args()
os.makedirs("results/common", exist_ok=True)

C = pd.read_csv(a.common); C["title"] = C.title.fillna(""); C["body_text"] = C.body_text.fillna("")
C["text"] = (C.title + " " + C.body_text).str.split().str.join(" ")
C = C.merge(pd.read_csv(a.raw)[["news_id", "publisher"]], on="news_id", how="left")

def extract(paths, bs=16):
    import tensorflow as tf
    from PIL import Image
    from tensorflow.keras.applications import MobileNetV2
    from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
    net = MobileNetV2(weights="imagenet", include_top=False, pooling="avg", input_shape=(224, 224, 3))
    out = []
    for i in range(0, len(paths), bs):
        x = np.stack([np.asarray(Image.open(p).convert("RGB").resize((224, 224), Image.BILINEAR), dtype="float32")
                      for p in paths[i:i+bs]])
        out.append(net.predict(preprocess_input(x), verbose=0))
    return np.vstack(out)

if os.path.exists(a.cache):
    z = np.load(a.cache, allow_pickle=True); F = dict(zip(z["ids"], z["X"]))
else:
    X = extract(C.image_path.tolist()); np.savez(a.cache, ids=C.news_id.values, X=X); F = dict(zip(C.news_id.values, X))
C["_i"] = np.arange(len(C)); IMG = np.stack([F[i] for i in C.news_id])

S = {s: C[C.split == s] for s in ("train", "val", "test")}
y = {s: S[s].reliability.values for s in S}
vec = TfidfVectorizer(**TFIDF_KW); T = {"train": vec.fit_transform(S["train"].text)}
for s in ("val", "test"): T[s] = vec.transform(S[s].text)
I = {s: IMG[S[s]._i.values] for s in S}
sc = StandardScaler().fit(I["train"])
LR = lambda it: LogisticRegression(max_iter=it, class_weight="balanced", random_state=42)

def fused(alpha=1.0, s="train"):
    return hstack([T[s], csr_matrix(alpha * normalize(I[s]))], format="csr")

R, P = {}, {}   # P: xác suất lớp 1 theo mô hình và tập
m = LR(1000).fit(T["train"], y["train"]);            P["text"] = {s: m.predict_proba(T[s])[:, 1] for s in S}
m = LR(2000).fit(sc.transform(I["train"]), y["train"]); P["image"] = {s: m.predict_proba(sc.transform(I[s]))[:, 1] for s in S}
m = LR(2000).fit(hstack([T["train"], csr_matrix(sc.transform(I["train"]))], format="csr"), y["train"])
P["v1"] = {s: m.predict_proba(hstack([T[s], csr_matrix(sc.transform(I[s]))], format="csr"))[:, 1] for s in S}
m = LR(2000).fit(fused(1.0), y["train"]);            P["v2"] = {s: m.predict_proba(fused(1.0, s))[:, 1] for s in S}

# X1
ref = {"text": (0.9524, 0.8819), "image": (0.8307, 0.5885), "v1": (0.8307, 0.5885), "v2": (0.9577, 0.8882)}
R["X1"] = {}
for k in P:
    mt = metrics(y["test"], (P[k]["test"] >= .5).astype(int), P[k]["test"]); R["X1"][k] = mt
    if abs(mt["acc"] - ref[k][0]) > .01 or abs(mt["macro_f1"] - ref[k][1]) > .01:
        print(f"[CẢNH BÁO] {k}: {mt['acc']:.4f}/{mt['macro_f1']:.4f} lệch so với báo cáo {ref[k]}")

# X2
grid = [0, .25, .5, 1, 2, 4]; rows = []
for al in grid:
    m = LR(2000).fit(fused(al), y["train"])
    pv, pt = m.predict_proba(fused(al, "val"))[:, 1], m.predict_proba(fused(al, "test"))[:, 1]
    rows.append(dict(alpha=al, val_macro_f1=metrics(y["val"], (pv >= .5).astype(int))["macro_f1"],
                     **{"test_" + k: v for k, v in metrics(y["test"], (pt >= .5).astype(int), pt).items()}))
X2 = pd.DataFrame(rows); X2.to_csv("results/common/x2_alpha.csv", index=False)
R["X2_best_alpha_on_val"] = float(X2.loc[X2.val_macro_f1.idxmax(), "alpha"])

# X3
rows = []
for w in np.arange(0, 1.01, .1):
    pv = w * P["text"]["val"] + (1 - w) * P["image"]["val"]; pt = w * P["text"]["test"] + (1 - w) * P["image"]["test"]
    rows.append(dict(w_text=round(w, 1), val_macro_f1=metrics(y["val"], (pv >= .5).astype(int))["macro_f1"],
                     **{"test_" + k: v for k, v in metrics(y["test"], (pt >= .5).astype(int), pt).items()}))
X3 = pd.DataFrame(rows); X3.to_csv("results/common/x3_late_fusion.csv", index=False)
R["X3_best_w_on_val"] = float(X3.loc[X3.val_macro_f1.idxmax(), "w_text"])

# X4
rng = np.random.default_rng(42); n = len(y["test"]); pr = {k: (P[k]["test"] >= .5).astype(int) for k in ("text", "v2")}
bs = {"text": [], "v2": [], "diff": []}
for _ in range(a.boot):
    ix = rng.integers(0, n, n)
    if len(set(y["test"][ix])) < 2: continue
    f = {k: f1_score(y["test"][ix], pr[k][ix], average="macro") for k in pr}
    bs["text"].append(f["text"]); bs["v2"].append(f["v2"]); bs["diff"].append(f["v2"] - f["text"])
R["X4"] = {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in bs.items()}

# X5
R["X5"] = {}
for k in ("text", "v2"):
    t = max(np.arange(.3, .91, .01), key=lambda t: fbeta_score(y["val"], (P[k]["val"] >= t).astype(int), beta=2, pos_label=0))
    R["X5"][k] = dict(threshold=float(t), **metrics(y["test"], (P[k]["test"] >= t).astype(int), P[k]["test"]))

# X6
cv = CountVectorizer(lowercase=False, token_pattern=r".+").fit(S["train"].publisher.astype(str))
mp = LR(1000).fit(cv.transform(S["train"].publisher.astype(str)), y["train"])
R["X6_publisher_only"] = metrics(y["test"], mp.predict(cv.transform(S["test"].publisher.astype(str))))

json.dump(R, open("results/common/x_summary.json", "w"), indent=2, default=float); print(json.dumps(R, indent=1, default=float))
