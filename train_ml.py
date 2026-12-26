"""Train two models on a public numeric feature table. Never accesses executable samples."""
import argparse, csv, hashlib, json, os, sys
from pathlib import Path
from statistics import median
from time import perf_counter_ns, thread_time_ns
from urllib.request import urlopen
import numpy as np
import pandas as pd
import psutil
from sklearn.model_selection import train_test_split
from sklearn.metrics import (confusion_matrix, accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, average_precision_score, roc_curve, precision_recall_curve)
import lightgbm as lgb
import xgboost as xgb
from pe_features import FEATURES,SCHEMA_VERSION
ROOT=Path(__file__).resolve().parent
SOURCE='https://raw.githubusercontent.com/urwithajit9/ClaMP/master/dataset/ClaMP_Raw-5184.csv'
SEED=37
HEADERS=['Метод','TP','FP','FN','TN','Accuracy, %','Precision, %','Recall, %','F1, %','FPR, %','ROC AUC','AP','Порог','Время, мс','CPU, мс','RSS, МиБ']
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def download(path):
    path.parent.mkdir(parents=True,exist_ok=True)
    with urlopen(SOURCE,timeout=30) as f:
        data=f.read(4*1024*1024+1)
    if len(data)>4*1024*1024 or not data.startswith(b'e_magic,'):
        raise ValueError('Ожидалась известная CSV-таблица числовых признаков.')
    path.write_bytes(data)
def clean(path):
    d=pd.read_csv(path)
    original=len(d); labels0=d['class'].value_counts().to_dict()
    req=['Machine','Magic',*FEATURES,'class']
    a=d[req].apply(pd.to_numeric,errors='coerce')
    mask=(a.Machine==332)&(a.Magic==267)&a['class'].isin([0,1])
    mask &= a[list(FEATURES)].notna().all(axis=1) & (a[list(FEATURES)]>=0).all(axis=1)
    a=a.loc[mask,list(FEATURES)+['class']].copy()
    a=a[(a.NumberOfSections>=1)&(a.NumberOfSections<=96)&(a.SizeOfOptionalHeader>=96)]
    valid=len(a)
    # Exact identical feature vectors: discard all conflicting vectors, then duplicates.
    freq=a.groupby(list(FEATURES),sort=False)['class'].transform('nunique')
    conflicting=int((freq>1).sum())
    a=a[freq==1]
    a=a.drop_duplicates(subset=list(FEATURES),keep='first')
    dedup=len(a)
    a=a.astype(np.int64)
    X=a[list(FEATURES)].astype(np.float32).to_numpy()
    # Float32 is used in both model inference paths: deduplicate again in that representation.
    b=pd.DataFrame(X,columns=FEATURES);b['class']=a['class'].to_numpy();b['row']=a.index.to_numpy()
    freq=b.groupby(list(FEATURES),sort=False)['class'].transform('nunique')
    float_conf=int((freq>1).sum());b=b[freq==1].drop_duplicates(subset=list(FEATURES))
    X=b[list(FEATURES)].to_numpy(np.float32);y=b['class'].to_numpy(int);ids=b['row'].to_numpy(int)
    return X,y,ids,dict(original_rows=original,original_labels={str(k):int(v) for k,v in labels0.items()},valid_PE32_x86=valid,invalid_or_unsupported=original-valid,conflicting_rows=conflicting,duplicate_rows=valid-conflicting-dedup,float32_conflicting_rows=float_conf,float32_removed_rows=dedup-len(b),clean_rows=len(b),clean_labels={str(k):int(v) for k,v in b['class'].value_counts().items()})
def choose_threshold(y,p):
    # Predeclared max F1 on validation, tie-break lower FPR / higher threshold.
    values=np.arange(.05,.951,.025)
    return float(max(values,key=lambda t:(f1_score(y,p>=t,zero_division=0),t)))
def score(y,p,t):
    pred=(p>=t).astype(int);tn,fp,fn,tp=map(int,confusion_matrix(y,pred,labels=[0,1]).ravel())
    return tp,fp,fn,tn,*[round(100*v,2) for v in (accuracy_score(y,pred),precision_score(y,pred,zero_division=0),recall_score(y,pred,zero_division=0),f1_score(y,pred,zero_division=0),fp/max(fp+tn,1))],round(roc_auc_score(y,p),5),round(average_precision_score(y,p),5),round(t,3)
def write_csv(p,headers,rows):
    with p.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f,delimiter=';');w.writerow(headers);w.writerows(rows)
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--csv',type=Path,default=ROOT/'data'/'ClaMP_Raw-5184.csv')
    parser.add_argument('--out',type=Path,default=ROOT/'models')
    parser.add_argument('--download',action='store_true',help='Only the public numeric CSV.')
    args=parser.parse_args()
    if args.download and not args.csv.exists(): download(args.csv)
    X,y,ids,stats=clean(args.csv)
    train,rem=train_test_split(np.arange(len(y)),test_size=.40,random_state=SEED,stratify=y)
    val,test=train_test_split(rem,test_size=.50,random_state=SEED+1,stratify=y[rem])
    assert not(set(train)&set(val) or set(train)&set(test) or set(val)&set(test))
    sets=[{tuple(row) for row in X[idx]} for idx in (train,val,test)]
    assert not(sets[0]&sets[1] or sets[0]&sets[2] or sets[1]&sets[2])
    out=args.out;out.mkdir(parents=True,exist_ok=True)
    print('Dataset:',stats,flush=True)
    # Fixed hyperparameters selected before test; early stopping uses validation only.
    a=lgb.LGBMClassifier(n_estimators=300,learning_rate=.045,num_leaves=23,min_child_samples=15,subsample=.85,subsample_freq=1,colsample_bytree=.85,random_state=SEED,verbosity=-1,n_jobs=2,deterministic=True,force_col_wise=True)
    a.fit(X[train],y[train],eval_set=[(X[val],y[val])],eval_metric='binary_logloss',callbacks=[lgb.early_stopping(25,verbose=False)])
    b=xgb.XGBClassifier(n_estimators=300,learning_rate=.045,max_depth=5,min_child_weight=2,subsample=.85,colsample_bytree=.85,random_state=SEED,n_jobs=2,tree_method='hist',eval_metric='logloss',early_stopping_rounds=25)
    b.fit(X[train],y[train],eval_set=[(X[val],y[val])],verbose=False)
    la=a.booster_;lb=b.get_booster()
    la.save_model(str(out/'lightgbm.txt'),num_iteration=a.best_iteration_)
    lb.save_model(str(out/'xgboost.json'))
    xtree=int(b.best_iteration)+1
    def p1(v):return la.predict(v,num_threads=2)
    def p2(v):return lb.predict(xgb.DMatrix(v,nthread=2),iteration_range=(0,xtree))
    def p3(v):return (p1(v)+p2(v))/2
    models=[('LightGBM',p1),('XGBoost',p2),('Ансамбль ML',p3)]
    rows=[];curves={};thresholds={};validation={}
    for name,predict in models:
        pv=predict(X[val]);t=choose_threshold(y[val],pv);thresholds[name]=round(t,3)
        validation[name]=dict(zip(HEADERS[1:13],score(y[val],pv,t)))
        times=[];cpus=[]
        for i in range(6):
            start=perf_counter_ns();cpu_start=thread_time_ns()
            pt=predict(X[test])
            if i:times.append((perf_counter_ns()-start)/1e6);cpus.append((thread_time_ns()-cpu_start)/1e6)
        row=(name,*score(y[test],pt,t),round(median(times),3),round(median(cpus),3),round(psutil.Process().memory_info().rss/2**20,3));rows.append(row)
        fpr,tpr,_=roc_curve(y[test],pt);pr,re,_=precision_recall_curve(y[test],pt)
        curves[name]=dict(roc_fpr=fpr.tolist(),roc_tpr=tpr.tolist(),pr_precision=pr.tolist(),pr_recall=re.tolist())
        print(row,flush=True)
    meta=dict(schema=SCHEMA_VERSION,features=list(FEATURES),source='ClaMP Raw-5184, Kumar et al.; public numerical CSV',source_url=SOURCE,source_sha256=sha(args.csv),seed=SEED,stats=stats,
        split={k:{'n':len(idx),'labels':{str(i):int((y[idx]==i).sum()) for i in (0,1)}} for k,idx in [('train',train),('validation',val),('test',test)]},
        thresholds=thresholds,validation_metrics=validation,xgb_trees=xtree,lightgbm_trees=int(a.best_iteration_),versions=dict(python=sys.version.split()[0],lightgbm=lgb.__version__,xgboost=xgb.__version__,sklearn=__import__('sklearn').__version__,numpy=np.__version__,pandas=pd.__version__),
        files={'lightgbm.txt':sha(out/'lightgbm.txt'),'xgboost.json':sha(out/'xgboost.json')},
        limits='Held-out internal split of an older primarily 32-bit dataset; no family or sample hashes for temporal/group external validation. Header features only. ROC/PR of statistical models, not full hybrid.')
    (out/'metadata.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding='utf-8')
    (out/'curves.json').write_text(json.dumps(curves,ensure_ascii=False),encoding='utf-8')
    write_csv(out/'metrics.csv',HEADERS,rows)
    write_csv(out/'split_manifest.csv',['Исходная строка (индекс с 0)','Набор','Метка'],[(int(ids[i]),name,int(y[i])) for name,idx in [('train',train),('validation',val),('test',test)] for i in idx])
    # Held-out numeric matrices only, no executable content or SHA256 identifiers.
    # A model-loaded inference test will use this same holdout, never train on it.
    np.savez_compressed(out/'holdout_features.npz',X=X[test],y=y[test])
    print('Models saved:',out,flush=True)
if __name__=='__main__':main()
