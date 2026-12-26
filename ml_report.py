"""Frozen numeric holdouts, repeated measurements without model fitting."""
from pathlib import Path
from time import perf_counter_ns, thread_time_ns
from statistics import median
import csv,json
ROOT=Path(__file__).resolve().parent
HEADERS=['Метод','TP','FP','FN','TN','Accuracy, %','Precision, %','Recall, %','F1, %','FPR, %','ROC AUC','AP','Порог','Время, мс','CPU, мс','RSS, МиБ']
def read_metrics():
    with (ROOT/'models'/'metrics.csv').open(encoding='utf-8-sig',newline='') as f:rows=list(csv.reader(f,delimiter=';'))
    old=[(r[0],*[int(v) for v in r[1:5]],*[float(v) for v in r[5:]]) for r in rows[1:]]
    extra=json.loads((ROOT/'models'/'hgb_holdout_report.json').read_text(encoding='utf-8'))
    return old+[tuple(extra['row'])]

def run_holdout():
    import numpy as np,psutil
    from ml_runtime import predict_batch,metadata
    from hgb_runtime import predict as predict_hgb,NAME
    from external_ml import metric_row
    m=metadata();n=m['split']['test']['n']
    with np.load(ROOT/'models'/'holdout_features.npz',allow_pickle=False) as d:X,y=d['X'],d['y']
    with np.load(ROOT/'models'/'holdout32.npz',allow_pickle=False) as d:Z,z=d['X'],d['y']
    if X.shape!=(n,22) or Z.shape!=(n,32) or y.shape!=(n,) or z.shape!=(n,) or not np.isin(y,[0,1]).all() or not np.isin(z,[0,1]).all():raise ValueError('Неверные контрольные данные')
    if set(zip(map(tuple,X),y))!=set(zip(map(tuple,Z[:,:22].astype(np.float32)),z)):raise ValueError('Разные контрольные выборки')
    results=[]
    for name in ('LightGBM','XGBoost','Ансамбль ML',NAME):
        def score():
            if name==NAME:return predict_hgb(Z)
            p,t=predict_batch(X,None if name=='Ансамбль ML' else name);return p[name],float(t[name])
        score();ts=[];cs=[]
        for i in range(3):
            start=perf_counter_ns();cp=thread_time_ns();pr,t=score();ts.append((perf_counter_ns()-start)/1e6);cs.append((thread_time_ns()-cp)/1e6)
        results.append(metric_row(name,z if name==NAME else y,pr,t,median(ts),median(cs),psutil.Process().memory_info().rss/2**20))
    return results

def curves():
    a=json.loads((ROOT/'models'/'curves.json').read_text(encoding='utf-8'));extra=json.loads((ROOT/'models'/'hgb_holdout_report.json').read_text(encoding='utf-8'));a[extra['row'][0]]=extra['curve'];return a
