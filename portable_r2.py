"""Numerical-tree fallback for the bundled R2 models (finite numeric vectors only).
Native libraries remain preferred. Verified against recorded held-out confusion matrices and AUC.
"""
import json,re,hashlib
from pathlib import Path
from functools import lru_cache
import numpy as np
ROOT=Path(__file__).resolve().parent/'models'
@lru_cache(maxsize=1)
def load():
    m=json.loads((ROOT/'metadata.json').read_text(encoding='utf-8'));raws={name:(ROOT/name).read_bytes() for name in ('lightgbm.txt','xgboost.json')}
    for n,b in raws.items():
        if hashlib.sha256(b).hexdigest()!=m['files'][n]:raise ValueError('checksum')
    ts=[]
    for tree in re.split(r'\nTree=\d+\n',raws['lightgbm.txt'].decode('utf-8'))[1:]:
        a={x.split('=',1)[0]:x.split('=',1)[1] for x in tree.splitlines() if '=' in x}
        if a['num_cat']!='0' or a['is_linear']!='0':raise ValueError('unsupported tree')
        fs,t,l,r,v,dt=[np.array(a[k].split(),dtype=t) for k,t in [('split_feature',int),('threshold',float),('left_child',int),('right_child',int),('leaf_value',float),('decision_type',int)]]
        if np.any((dt&1)!=0) or np.any((dt&12)!=0):raise ValueError('unsupported split')
        ts.append((fs,t,l,r,v))
    a=json.loads(raws['xgboost.json'])['learner']
    if a['objective']['name']!='binary:logistic' or a['learner_model_param']['base_score']!='[5E-1]':raise ValueError('unsupported objective')
    xt=[]
    for tr in a['gradient_booster']['model']['trees'][:int(m['xgb_trees'])]:
        if any(tr['split_type']):raise ValueError('unsupported split')
        xt.append(tuple(np.asarray(tr[k],dtype=dt) for k,dt in [('left_children',int),('right_children',int),('split_indices',int),('split_conditions',np.float32)]))
    return ts,xt,m

def lg(X,trees):
    out=np.zeros(len(X));rows=np.arange(len(X))
    for f,t,l,r,v in trees:
        n=np.zeros(len(X),int)
        while True:
            act=rows[n>=0]
            if not len(act):break
            k=n[act];n[act]=np.where(X[act,f[k]]<=t[k],l[k],r[k])
        out+=v[-n-1]
    return 1/(1+np.exp(-out))

def xgb(X,trees):
    out=np.zeros(len(X),np.float32);rows=np.arange(len(X))
    for l,r,f,t in trees:
        n=np.zeros(len(X),int)
        while True:
            act=rows[l[n]>=0]
            if not len(act):break
            k=n[act];n[act]=np.where(X[act,f[k]]<t[k],l[k],r[k])
        out+=t[n]
    return 1/(1+np.exp(-out))

def predict(values,selection):
    X=np.asarray(values,dtype=np.float32)
    if X.ndim!=2 or X.shape[1]!=22 or not np.isfinite(X).all():raise ValueError('features')
    a,b,m=load()
    if selection=='LightGBM':return {'LightGBM':lg(X,a)},m['thresholds']
    if selection=='XGBoost':return {'XGBoost':xgb(X,b)},m['thresholds']
    p,q=lg(X,a),xgb(X,b);return {'LightGBM':p,'XGBoost':q,'Ансамбль ML':(p+q)/2},m['thresholds']
