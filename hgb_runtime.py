"""Frozen numerical HistGradientBoosting inference. No pickle, no file execution."""
import hashlib,json
from pathlib import Path
from functools import lru_cache
import numpy as np
from struct import unpack_from
from pe_features import FEATURES,extract
from ml_runtime import ModelUnavailable
NAME='HistGradientBoosting'
EXTRA=('e_lfanew','PointerToSymbolTable','NumberOfSymbols','AddressOfEntryPoint','ImageBase','CheckSum','SizeOfStackReserve','SizeOfHeapReserve','SizeOfHeapCommit','LoaderFlags')
FEATURES32=FEATURES+EXTRA
ROOT=Path(__file__).resolve().parent
@lru_cache(maxsize=1)
def load():
    p=ROOT/'models'/'hgb32.json'
    try:
        raw=p.read_bytes()
        if hashlib.sha256(raw).hexdigest()!=EXPECTED:raise ValueError('checksum')
        m=json.loads(raw);assert m['features']==list(FEATURES32) and 0<m['threshold']<1
        return m,tuple(np.asarray(t,dtype=float) for t in m['trees'])
    except (OSError,ValueError,TypeError,KeyError,AssertionError) as e:raise ModelUnavailable('Модель ML-R3 отсутствует или повреждена.') from e

def extract32(data):
    v=extract(data)
    if v is None:return None
    h=unpack_from('<I',data,60)[0];o=h+24
    def u(pos):return unpack_from('<I',data,pos)[0]
    return (*v,h,u(h+12),u(h+16),u(o+16),u(o+28),u(o+64),u(o+72),u(o+80),u(o+84),u(o+88))

def predict(X):
    m,trees=load();X=np.array(X,dtype=float,copy=True)
    if X.ndim!=2 or X.shape[1]!=32 or not np.isfinite(X).all():raise ModelUnavailable('Некорректные 32 признака.')
    X[:,:22]=X[:,:22].astype(np.float32)
    raw=np.full(len(X),m['baseline']);rows=np.arange(len(X));
    for t in trees:
        n=np.zeros(len(X),int)
        while True:
            act=rows[t[n,6]==0]
            if not len(act):break
            k=n[act];z=X[act,t[k,1].astype(int)];lef=z<=t[k,2];n[act]=np.where(lef,t[k,4],t[k,5]).astype(int)
        raw+=t[n,0]
    return 1/(1+np.exp(-raw)),float(m['threshold'])

EXPECTED="21226bf230e0fac795e65d2bb2e8cbaa4e1a9b5d4e94b7d576b1ad2d1cc29198"
