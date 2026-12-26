"""Reproducible two-source training on numerical features; no executables."""
import argparse, csv, hashlib, json, sys
from pathlib import Path
from statistics import median
from time import perf_counter_ns, thread_time_ns
import numpy as np
import pandas as pd
import psutil
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_curve, precision_recall_curve
import lightgbm as lgb
import xgboost as xgb
from pe_features import FEATURES, SCHEMA_VERSION
from external_ml import prepare_external
from train_ml import clean, score, write_csv, HEADERS, sha

ROOT=Path(__file__).resolve().parent
CLA_SHA='3f63b88f9d9563394ece5c28bf90fffede46f241dac0d30e0228bb78febaff37'
EXT_SHA='71f3904f93b0b7ff524fea453fdd42d08c339e7706e79f07d92a7462d2601998'
SEED=2026
NAMES=('LightGBM','XGBoost','Ансамбль ML')

def split_info(y,domain,ix):
    return {'n':len(ix),'labels':{str(k):int((y[ix]==k).sum()) for k in (0,1)},
            'sources':{s:{str(k):int(((domain[ix]==s)&(y[ix]==k)).sum()) for k in (0,1)}
                       for s in ('ClaMP','Yousuf')}}

def weights(y,domain):
    # Equal contribution from each source/class cohort.
    w=np.zeros(len(y),dtype=float)
    for s in ('ClaMP','Yousuf'):
        for k in (0,1):
            m=(domain==s)&(y==k)
            if not m.any():raise ValueError('Missing source/class cohort')
            w[m]=len(y)/4/m.sum()
    return w

def choose(y,p,d):
    # Operational target fixed before test: validation FPR <=10% in both sources,
    # then maximize mean recall across equally weighted sources. If no target is
    # achievable, minimize worst FPR; no test data used for threshold selection.
    grid=np.arange(.01,.991,.01)
    best=None
    for t in grid:
        fpr=[];rec=[]
        for s in ('ClaMP','Yousuf'):
            q=d==s
            fpr.append(float((p[q&(y==0)]>=t).mean()))
            rec.append(float((p[q&(y==1)]>=t).mean()))
        ok=max(fpr)<=.10
        key=(ok, np.mean(rec) if ok else -max(fpr), -max(fpr), -np.mean(fpr), float(t))
        if best is None or key>best[0]:best=(key,float(t),fpr,rec)
    return round(best[1],2),dict(fpr=best[2],recall=best[3],target_met=bool(best[0][0]))

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--out',type=Path,default=ROOT/'models')
    ap.add_argument('--baseline',type=Path)
    args=ap.parse_args()
    cfile=ROOT/'data'/'ClaMP_Raw-5184.csv'
    efile=ROOT/'data'/'PE_Header_CyberGuard.csv'
    if sha(cfile)!=CLA_SHA or sha(efile)!=EXT_SHA:
        raise ValueError('Source file checksum mismatch')
    Xc,yc,ids,stats=clean(cfile)
    split=pd.read_csv(ROOT/'data'/'ClaMP_original_split.csv',sep=';')
    mapping=dict(zip(split.iloc[:,0],split.iloc[:,1]))
    cs=np.array([mapping[int(i)] for i in ids])
    Xe,ye,exstats=prepare_external(efile,reference=cfile,reference_sha=CLA_SHA)
    # Exact vectors already excluded across sources and deduplicated.
    assert not set(map(tuple,Xc))&set(map(tuple,Xe))
    et,rem=train_test_split(np.arange(len(ye)),test_size=.40,random_state=SEED,stratify=ye)
    ev,eh=train_test_split(rem,test_size=.50,random_state=SEED+1,stratify=ye[rem])
    X=np.concatenate((Xc,Xe));y=np.concatenate((yc,ye))
    domain=np.array(['ClaMP']*len(yc)+['Yousuf']*len(ye))
    n=len(yc)
    spl={name:np.concatenate((np.where(cs==name)[0],idx+n)) for name,idx in
         [('train',et),('validation',ev),('test',eh)]}
    train,val,test=(spl[k] for k in ('train','validation','test'))
    assert len(np.unique(np.concatenate([train,val,test])))==len(X)
    assert len(set(map(tuple,X)))==len(X)
    print('Split', {k:split_info(y,domain,v) for k,v in spl.items()},flush=True)
    wt=weights(y[train],domain[train]);wv=weights(y[val],domain[val])
    a=lgb.LGBMClassifier(n_estimators=600,learning_rate=.045,num_leaves=47,
        min_child_samples=15,subsample=.85,subsample_freq=1,colsample_bytree=.85,
        reg_lambda=1,random_state=SEED,verbosity=-1,n_jobs=2,deterministic=True,force_col_wise=True)
    a.fit(X[train],y[train],sample_weight=wt,eval_set=[(X[val],y[val])],
          eval_sample_weight=[wv],eval_metric='binary_logloss',
          callbacks=[lgb.early_stopping(35,verbose=False)])
    b=xgb.XGBClassifier(n_estimators=600,learning_rate=.045,max_depth=6,min_child_weight=2,
        subsample=.85,colsample_bytree=.85,reg_lambda=1,random_state=SEED,n_jobs=2,
        tree_method='hist',eval_metric='logloss',early_stopping_rounds=35)
    b.fit(X[train],y[train],sample_weight=wt,eval_set=[(X[val],y[val])],
          sample_weight_eval_set=[wv],verbose=False)
    la=a.booster_;lb=b.get_booster();xtree=int(b.best_iteration)+1
    def p1(v):return la.predict(v,num_threads=2)
    def p2(v):return lb.predict(xgb.DMatrix(v,nthread=2),iteration_range=(0,xtree))
    def p3(v):return (p1(v)+p2(v))/2
    funcs=dict(zip(NAMES,(p1,p2,p3)))
    thresholds={};validation={}
    for name,predict in funcs.items():
        t,details=choose(y[val],predict(X[val]),domain[val])
        thresholds[name]=t;validation[name]=details
    print('Fixed validation thresholds',thresholds,validation,flush=True)
    out=args.out;out.mkdir(parents=True,exist_ok=True)
    la.save_model(str(out/'lightgbm.txt'),num_iteration=a.best_iteration_)
    lb.save_model(str(out/'xgboost.json'))
    rows=[];curves={};comparison=[]
    # Only now use reserved test partitions, for old and new on identical rows.
    old=None;oldthreshold=None
    if args.baseline:
        m=json.loads((args.baseline/'metadata.json').read_text(encoding='utf-8'))
        ao=lgb.Booster(model_str=(args.baseline/'lightgbm.txt').read_text(encoding='utf-8'))
        bo=xgb.Booster();bo.load_model(bytearray((args.baseline/'xgboost.json').read_bytes()))
        old1=ao.predict(X[test],num_threads=2)
        old2=bo.predict(xgb.DMatrix(X[test],nthread=2),iteration_range=(0,int(m['xgb_trees'])))
        old=dict(zip(NAMES,(old1,old2,(old1+old2)/2)))
        oldthreshold=m['thresholds']
    for name,predict in funcs.items():
        t=thresholds[name];times=[];cpus=[]
        predict(X[test])
        for _ in range(5):
            start=perf_counter_ns();cp=thread_time_ns();pt=predict(X[test])
            times.append((perf_counter_ns()-start)/1e6);cpus.append((thread_time_ns()-cp)/1e6)
        row=(name,*score(y[test],pt,t),round(median(times),3),round(median(cpus),3),
             round(psutil.Process().memory_info().rss/2**20,3));rows.append(row)
        fpr,tpr,_=roc_curve(y[test],pt);pr,re,_=precision_recall_curve(y[test],pt)
        curves[name]=dict(roc_fpr=fpr.tolist(),roc_tpr=tpr.tolist(),pr_precision=pr.tolist(),pr_recall=re.tolist())
        for s in ('ClaMP','Yousuf','Объединённая'):
            mask=np.ones(len(test),dtype=bool) if s=='Объединённая' else domain[test]==s
            for rev,pp,th in ([('ML-R1',old[name][mask],oldthreshold[name])] if old is not None else [])+[('ML-R2',pt[mask],t)]:
                z=score(y[test][mask],pp,th)
                bacc=round((z[6]+100-z[8])/2,2)
                comparison.append((rev,s,name,len(pp),*z,bacc))
        print(row,flush=True)
    meta=dict(schema=SCHEMA_VERSION,model_revision='ML-R2',features=list(FEATURES),
        source='ClaMP Raw-5184 + Windows Malware Detection Dataset (Yousuf, 2023)',
        source_sha256=CLA_SHA,reference_sets=[
            {'filename':cfile.name,'sha256':CLA_SHA,'name':'ClaMP'},
            {'filename':efile.name,'sha256':EXT_SHA,'name':'Yousuf (преобразованный CSV)'}],
        seed=SEED,stats={'ClaMP':stats,'Yousuf':exstats},
        split={k:split_info(y,domain,v) for k,v in spl.items()},
        thresholds=thresholds,validation_metrics=validation,xgb_trees=xtree,
        lightgbm_trees=int(a.best_iteration_),versions=dict(python=sys.version.split()[0],
        lightgbm=lgb.__version__,xgboost=xgb.__version__,sklearn=__import__('sklearn').__version__,
        numpy=np.__version__,pandas=pd.__version__),
        files={'lightgbm.txt':sha(out/'lightgbm.txt'),'xgboost.json':sha(out/'xgboost.json')},
        limits='Both sources have been used for training in R2; the held-out split is not a third independent corpus. The prior R1 external test remains valid. Numerical header ML only. Test split not used in fitting or threshold selection; exact vector overlap excluded, family/time independence not established.')
    (out/'metadata.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding='utf-8')
    (out/'curves.json').write_text(json.dumps(curves,ensure_ascii=False),encoding='utf-8')
    write_csv(out/'metrics.csv',HEADERS,rows)
    write_csv(out/'comparison_r1_r2.csv',['Ревизия','Источник','Метод','Всего',*HEADERS[1:13],'Balanced accuracy, %'],comparison)
    write_csv(out/'split_manifest.csv',['Источник','Индекс очищенного вектора','Набор','Метка'],
              [(domain[i],i if i<n else i-n,k,int(y[i])) for k,ix in spl.items() for i in ix])
    np.savez_compressed(out/'holdout_features.npz',X=X[test],y=y[test],domain=domain[test])
    print('Models saved',out,flush=True)
if __name__=='__main__':main()
