"""Model loading and scoring. Native model formats, not pickle."""
from pathlib import Path
import hashlib,json,math
from functools import lru_cache
from pe_features import FEATURES,SCHEMA_VERSION
ROOT=Path(__file__).resolve().parent
class ModelUnavailable(RuntimeError): pass
def metadata(folder=None):
    f=Path(folder or ROOT/'models')
    try:
        m=json.loads((f/'metadata.json').read_text(encoding='utf-8'))
        if m['schema']!=SCHEMA_VERSION or m['features']!=list(FEATURES):
            raise ValueError('schema')
        if not (0<int(m['xgb_trees'])<=10000):
            raise ValueError('trees')
        for label in ('LightGBM','XGBoost','Ансамбль ML'):
            v=float(m['thresholds'][label])
            if not math.isfinite(v) or not 0<v<1:raise ValueError('threshold')
        return m
    except (OSError,ValueError,TypeError,KeyError) as e:
        raise ModelUnavailable('Модели отсутствуют или схема несовместима.') from e
@lru_cache(maxsize=1)
def _load():
    import numpy as np
    import lightgbm as lgb
    import xgboost as xgb
    f=ROOT/'models';m=metadata(f)
    for name in ('lightgbm.txt','xgboost.json'):
        p=f/name
        if p.stat().st_size>64*1024**2 or hashlib.sha256(p.read_bytes()).hexdigest()!=m['files'][name]:
            raise ModelUnavailable('Нарушена целостность файлов моделей.')
    a=lgb.Booster(model_str=(f/'lightgbm.txt').read_text(encoding='utf-8'))
    b=xgb.Booster(params={'nthread':1});b.load_model(bytearray((f/'xgboost.json').read_bytes()))
    if a.num_feature()!=len(FEATURES) or b.num_features()!=len(FEATURES):
        raise ModelUnavailable('Число признаков не совпадает.')
    return np,xgb,a,b,m
def predict_batch(values, selection=None):
    try:
        try:
            np,xgb,a,b,m=_load()
        except ImportError:
            from portable_r2 import predict
            return predict(values,selection)
        X=np.asarray(values,dtype=np.float32)
        if X.ndim!=2 or X.shape[1]!=len(FEATURES) or not np.isfinite(X).all():
            raise ValueError('features')
        if selection=='LightGBM':
            return {'LightGBM':a.predict(X,num_threads=1)},m['thresholds']
        if selection=='XGBoost':
            return {'XGBoost':b.predict(xgb.DMatrix(X,nthread=1),iteration_range=(0,int(m['xgb_trees'])))},m['thresholds']
        p1=a.predict(X,num_threads=1)
        p2=b.predict(xgb.DMatrix(X,nthread=1),iteration_range=(0,int(m['xgb_trees'])))
        return {'LightGBM':p1,'XGBoost':p2,'Ансамбль ML':(p1+p2)/2},m['thresholds']
    except Exception as e:
        if isinstance(e,ModelUnavailable):raise
        raise ModelUnavailable('ML недоступно: проверьте библиотеки и модели.') from e
def evaluate_features(vector,selection=None):
    p,t=predict_batch([vector],selection)
    out={name:(float(p[name][0]),float(t[name])) for name in p}
    if not all(math.isfinite(v) and 0<=v<=1 for v,_ in out.values()):
        raise ModelUnavailable('Некорректная оценка модели.')
    return out
def ready():
    try:metadata();return True
    except ModelUnavailable:return False
