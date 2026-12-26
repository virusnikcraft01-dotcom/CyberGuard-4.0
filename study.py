import sys, json, time
from pathlib import Path
import pandas as pd, numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, f1_score, confusion_matrix, precision_score, recall_score, balanced_accuracy_score
sys.path[:0]=['cg_mixed_update','cyberguard_release']
import external_ml as em
F=list(em.FEATURES)
E=['e_lfanew','PointerToSymbolTable','NumberOfSymbols','AddressOfEntryPoint','ImageBase','CheckSum','SizeOfStackReserve','SizeOfHeapReserve','SizeOfHeapCommit','LoaderFlags']
C=F+E

def clean(a,baseline=None):
    a=a[['Machine','Magic']+C+['class']].apply(pd.to_numeric,errors='coerce')
    a=a.loc[(a.Machine==332)&(a.Magic==267)&a['class'].isin([0,1]) & a.NumberOfSections.between(1,96)&(a.SizeOfOptionalHeader>=96)].copy()
    v=a[F].to_numpy(dtype=np.float64)
    a=a.loc[np.isfinite(v).all(axis=1)&(v>=0).all(axis=1)&(v<=2**32-1).all(axis=1)&(v==np.floor(v)).all(axis=1)].copy()
    known=a[F].astype(np.float32).drop_duplicates()
    a[F]=a[F].astype(np.float32)
    a=a.loc[a.groupby(F,sort=False)['class'].transform('nunique')==1].drop_duplicates(F)
    if baseline is not None:a=a.loc[~pd.MultiIndex.from_frame(a[F]).isin(pd.MultiIndex.from_frame(baseline))]
    a=a.reset_index(drop=True)
    for c in E:
        a[c]=a[c].where(a[c].between(0,2**32-1)&(a[c]==np.floor(a[c])))
    return a,known

def ransom():
    raw=pd.read_csv('upload/Ransomware_headers(1).csv'); out=[]
    for r in raw.itertuples(index=False,name=None):
        data=r[4:];label=r[2]
        def n(o,s):
            if o<0 or o+s>len(data):raise ValueError
            return sum(int(data[o+i])*256**i for i in range(s))
        try:
            h=n(60,4);o=h+24
            if n(0,2)!=0x5a4d or h<64 or n(h,4)!=0x4550 or n(h+4,2)!=332 or n(o,2)!=267:continue
            v=(n(h+6,2),n(h+20,2),n(h+22,2),n(o+2,1),n(o+3,1),n(o+4,4),n(o+8,4),n(o+12,4),n(o+20,4),n(o+32,4),n(o+36,4),n(o+40,2),n(o+42,2),n(o+44,2),n(o+46,2),n(o+48,2),n(o+50,2),n(o+56,4),n(o+60,4),n(o+68,2),n(o+70,2),n(o+92,4))
            e=(h,n(h+12,4),n(h+16,4),n(o+16,4),n(o+28,4),n(o+64,4),n(o+72,4),n(o+80,4),n(o+84,4),n(o+88,4))
            out.append((332,267,*v,*e,label))
        except ValueError:continue
    return pd.DataFrame(out,columns=['Machine','Magic',*C,'class'])

c0=pd.read_csv('cg_mixed_update/data/ClaMP_Raw-5184.csv'); y0=pd.read_csv('upload/PE_Header.csv'); y0['class']=(y0.Type!=0).astype(int)
c,ck=clean(c0); y,yk=clean(y0,ck); r,rk=clean(ransom(),pd.concat([ck,yk]).drop_duplicates())
print('counts',len(c),len(y),len(r),flush=True)
assert (len(c),len(y),len(r))==(3886,16242,943)
# Preserve old split and verify it against the stored held-out vectors before fitting.
m=pd.read_csv('cg_mixed_update/models/split_manifest.csv',sep=';'); print(m.columns.to_list(),flush=True)
parts=[]
for src,df in [('ClaMP',c),('Yousuf',y)]:
    sub=m.loc[m.iloc[:,0]==src].set_index(m.columns[1]).sort_index()
    assert np.array_equal(sub.iloc[:,-1],df['class'])
    df=df.copy();df['source']=src;df['split']=sub.iloc[:,-2].to_numpy();parts.append(df)
a=pd.concat(parts,ignore_index=True);r['source']='Moreira';r['split']='development_external'
# Verify old holdout as an unordered set, because split manifest groups data by source.
old=np.load('cg_mixed_update/models/holdout_features.npz'); h=a.loc[a.split=='test']
assert set(zip(map(tuple,h[F].to_numpy(np.float32)),h['class']))==set(zip(map(tuple,old['X']),old['y']))
print('holdout confirmed',len(h),'missing extra',a[E].isna().sum().to_dict(),flush=True)

def get_w(d):
    n=d.groupby(['source','class'])['class'].transform('size');return len(d)/(4*n)

def pick(d,p):
    y=d['class'].to_numpy();s=d.source.to_numpy();best=None
    for t in np.arange(.01,.991,.01):
        fs=[np.mean(p[(s==k)&(y==0)]>=t) for k in ['ClaMP','Yousuf']];rs=[np.mean(p[(s==k)&(y==1)]>=t) for k in ['ClaMP','Yousuf']];ok=max(fs)<=.10
        key=(ok,np.mean(rs) if ok else -max(fs),-max(fs),-np.mean(fs),t)
        if best is None or key>best[0]:best=(key,t)
    return float(round(best[1],2))

def score(d,p,t):
    y=d['class'].to_numpy();z=p>=t;tn,fp,fn,tp=confusion_matrix(y,z,labels=[0,1]).ravel();return dict(n=len(y),accuracy=round((tp+tn)/len(y)*100,2),recall=round(100*tp/(tp+fn),2),fpr=round(100*fp/(fp+tn),2),f1=round(100*f1_score(y,z),2),auc=round(roc_auc_score(y,p),5),balanced_accuracy=round(balanced_accuracy_score(y,z)*100,2),tp=int(tp),fp=int(fp),fn=int(fn),tn=int(tn))
train=a[a.split=='train'];v=a[a.split=='validation'];h=a[a.split=='test']; metrics=[]
for cols in [F,C]:
    # Same estimator, hyperparameters, partitions and threshold rule to isolate the feature set.
    model=HistGradientBoostingClassifier(max_iter=250,learning_rate=.05,max_leaf_nodes=31,min_samples_leaf=20,l2_regularization=1,early_stopping=False,random_state=2026)
    model.fit(train[cols],train['class'],sample_weight=get_w(train));t=pick(v,model.predict_proba(v[cols])[:,1]); print('trained',len(cols),'threshold',t,flush=True)
    if cols==C:
        import sklearn, hashlib
        trees=[]
        for (tree,) in model._predictors:
            trees.append([[float(n['value']),int(n['feature_idx']),float(n['num_threshold']),int(n['missing_go_to_left']),int(n['left']),int(n['right']),int(n['is_leaf'])] for n in tree.nodes])
        candidate=dict(model='HistGradientBoostingClassifier',revision='ML-R3-candidate',features=C,threshold=t,baseline=float(model._baseline_prediction.item()),trees=trees,sklearn_version=sklearn.__version__,seed=2026,training_sources=[{'file':p,'sha256':hashlib.sha256(Path(p).read_bytes()).hexdigest()} for p in ['cg_mixed_update/data/ClaMP_Raw-5184.csv','upload/PE_Header.csv']],notes='Moreira external results used for development comparison, not a new independent test. No fitting on Moreira.')
        Path('cg_feature_study/candidate.json').write_text(json.dumps(candidate,allow_nan=False,separators=(',',':')))
        # Validate the portable numeric-tree export against sklearn inference.
        X=h[C].to_numpy(dtype=float);raw=np.full(len(X),candidate['baseline'])
        for tree in trees:
            for i,row in enumerate(X):
                k=0
                while not tree[k][6]:
                    node=tree[k];z=row[node[1]];k=node[4] if (bool(node[3]) if np.isnan(z) else z<=node[2]) else node[5]
                raw[i]+=tree[k][0]
        pred=1/(1+np.exp(-raw));assert np.allclose(pred,model.predict_proba(h[C])[:,1],rtol=0,atol=1e-12)
        print('Portable model verified',len(X),flush=True)
    for name,d in [('heldout',h),('heldout_ClaMP',h[h.source=='ClaMP']),('heldout_Yousuf',h[h.source=='Yousuf']),('Moreira_development',r)]:
        z=score(d,model.predict_proba(d[cols])[:,1],t);z.update(feature_count=len(cols),subset=name,threshold=t);metrics.append(z);print(z,flush=True)
Path('cg_feature_study/metrics.json').write_text(json.dumps(metrics,indent=2));pd.DataFrame(metrics).to_csv('cg_feature_study/metrics.csv',index=False)
