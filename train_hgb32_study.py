"""Optional reproduction of the feature-count experiment. Never writes frozen model files."""
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from external_ml import metric_row
from hgb_runtime import FEATURES32
ROOT=Path(__file__).resolve().parent

def main():
    a=pd.read_csv(ROOT/'data'/'ML_R3_numeric_partitions.csv');train=a[a.split=='train'];v=a[a.split=='validation'];h=a[a.split=='test'];r=pd.read_csv(ROOT/'data'/'ML_R3_development_943.csv');
    w=len(train)/(4*train.groupby(['source','class'])['class'].transform('size'))
    for cols in (list(FEATURES32[:22]),list(FEATURES32)):
        m=HistGradientBoostingClassifier(max_iter=250,learning_rate=.05,max_leaf_nodes=31,min_samples_leaf=20,l2_regularization=1,early_stopping=False,random_state=2026)
        m.fit(train[cols],train['class'],sample_weight=w);pv=m.predict_proba(v[cols])[:,1];y=v['class'].to_numpy();s=v.source.to_numpy();best=None
        for t in np.arange(.01,.991,.01):
            fs=[np.mean(pv[(s==k)&(y==0)]>=t) for k in ('ClaMP','Yousuf')];rs=[np.mean(pv[(s==k)&(y==1)]>=t) for k in ('ClaMP','Yousuf')];ok=max(fs)<=.10;key=(ok,np.mean(rs) if ok else -max(fs),-max(fs),-np.mean(fs),t)
            if best is None or key>best[0]:best=(key,t)
        t=round(float(best[1]),2)
        for name,d in [('heldout',h),('development',r)]:
            result=metric_row(name,d['class'].to_numpy(),m.predict_proba(d[cols])[:,1],t,0,0,0);print(len(cols),result[:13])
    print('Research reproduction only; frozen models untouched.')
if __name__=='__main__':main()
