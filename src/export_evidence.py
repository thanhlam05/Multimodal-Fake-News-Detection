"""Export per-item predictions from existing saved models; no retraining."""
from pathlib import Path
import sys, platform
import numpy as np
import pandas as pd
import joblib, sklearn
from scipy.sparse import csr_matrix, hstack
from sklearn.preprocessing import normalize
from sklearn.metrics import classification_report, confusion_matrix
R=Path(__file__).resolve().parents[1]
D=R/'data/processed/common'; M=R/'models/common'; O=R/'results/common'; E=O/'evidence'; E.mkdir(parents=True,exist_ok=True)
print('Python:',sys.version,'OS:',platform.platform(),'sklearn:',sklearn.__version__)
splits={s:pd.read_csv(D/f'{s}.csv') for s in ('train','validation','test')}
for s,d in splits.items(): print(s,len(d),d.reliability.value_counts().sort_index().to_dict())
for a,b in [('train','validation'),('train','test'),('validation','test')]:
 print('Overlap',a,b,'URL image:',len(set(splits[a].image)&set(splits[b].image)),'news_id:',len(set(splits[a].news_id)&set(splits[b].news_id)))
vec=joblib.load(M/'tfidf_vectorizer_common.pkl'); scaler=joblib.load(M/'image_scaler.pkl')
models={n:joblib.load(M/f) for n,f in [('text','logistic_regression_text_common.pkl'),('image','logistic_regression_image.pkl'),('v1','logistic_regression_multimodal.pkl'),('v2','logistic_regression_multimodal_v2.pkl')]}
with np.load(O/'image_features_common.npz',allow_pickle=True) as z:
 for s,d in splits.items():
  y=d.reliability.astype(int).to_numpy(); v=z[f'{s}_features']; assert np.array_equal(d.news_id.to_numpy(),z[f'{s}_ids']); assert np.array_equal(y,z[f'{s}_labels'])
  t=(d.title.fillna('').astype(str).str.strip()+' '+d.body_text.fillna('').astype(str).str.strip()).str.replace(r'\s+',' ',regex=True).str.strip()
  x=vec.transform(t); vs=scaler.transform(v); vn=normalize(v,norm='l2',axis=1)
  inputs={'text':x,'image':vs,'v1':hstack([x,csr_matrix(vs)],format='csr'),'v2':hstack([x,csr_matrix(vn)],format='csr')}
  print(s,'shapes:',{k:a.shape for k,a in inputs.items()}); print('Median norms text/raw image/scaled image/L2 image:',np.median(np.sqrt(np.asarray(x.multiply(x).sum(axis=1)).ravel())),*[np.median(np.linalg.norm(a,axis=1)) for a in (v,vs,vn)])
  if s=='train': continue
  out=d[[c for c in ['news_id','title','body_text','url','image_path','reliability'] if c in d]].copy()
  for k,m in models.items():
   p=m.predict(inputs[k]); prob=m.predict_proba(inputs[k]); out[k+'_pred']=p; out[k+'_p0']=prob[:,list(m.classes_).index(0)]; out[k+'_p1']=prob[:,list(m.classes_).index(1)]
   print(s,k,'\n',classification_report(y,p,labels=[0,1],digits=4,zero_division=0),confusion_matrix(y,p,labels=[0,1]))
  out.to_csv(E/f'{s}_predictions.csv',index=False,encoding='utf-8-sig'); errors=out[out.v2_pred!=y]; errors.to_csv(E/f'{s}_v2_errors.csv',index=False,encoding='utf-8-sig')
  if s=='test': print(errors[['news_id','reliability','v2_pred','v2_p1']].to_string(index=False)); print('Paired correctness text vs v2:\n',pd.crosstab(out.text_pred==y,out.v2_pred==y))
print('Evidence directory:',E)
