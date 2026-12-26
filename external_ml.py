"""External evaluation of pre-extracted, labelled PE-header numbers only."""
from pathlib import Path
from datetime import datetime
import hashlib
import json
import csv
import time
import math
import io
import numpy as np
import pandas as pd
from pe_features import FEATURES
from hgb_runtime import EXTRA,FEATURES32,NAME as HGB_NAME,predict as predict_hgb
from ml_runtime import metadata, predict_batch
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve, precision_recall_curve

ROOT = Path(__file__).resolve().parent
MAX_BYTES = 64 * 1024 * 1024
MAX_ROWS = 100_000
NEEDED = ['Machine', 'Magic', *FEATURES, 'class']
HEADERS = ['Метод','TP','FP','FN','TN','Accuracy, %','Precision, %','Recall, %','F1, %','FPR, %','ROC AUC','AP','Порог','Время пакета, мс','CPU, мс','RSS, МиБ']


def _read(path,include_extra=False):
    path = Path(path)
    if path.suffix.lower() != '.csv':
        raise ValueError('Требуется CSV с числовыми признаками.')
    with path.open('rb') as f:
        data = f.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise ValueError('Размер CSV ограничен 64 МиБ.')
    try:
        # UTF-8/UTF-8 BOM, allow comma or semicolon, no embedded commands.
        content = data.decode('utf-8-sig')
        first = content.splitlines()[0]
        if '\x00' in content:
            raise ValueError('Требуется текстовый CSV.')
        delim = ';' if first.count(';') > first.count(',') else ','
        columns = next(csv.reader([first], delimiter=delim))
        if len(set(columns)) != len(columns):
            raise ValueError('В CSV повторяются имена столбцов.')
        missing = [c for c in NEEDED if c not in columns]
        if missing:
            raise ValueError('Не найдены столбцы: ' + ', '.join(missing))
        selected=NEEDED+list(EXTRA) if include_extra and set(EXTRA).issubset(columns) else NEEDED
        a = pd.read_csv(io.StringIO(content),sep=delim,usecols=selected,
                        nrows=MAX_ROWS+1, on_bad_lines='error')
    except (UnicodeError, IndexError, pd.errors.ParserError, pd.errors.EmptyDataError) as e:
        raise ValueError('Неверный формат CSV. Ожидается UTF-8 и числовые столбцы.') from e
    if len(a)>MAX_ROWS:
        raise ValueError('Не более 100 000 строк за испытание.')
    return a, hashlib.sha256(data).hexdigest()


def _valid(a):
    has_extra=set(EXTRA).issubset(a.columns)
    a = a[NEEDED+(list(EXTRA) if has_extra else [])].apply(pd.to_numeric,errors='coerce')
    arch=(a.Machine==332)&(a.Magic==267)
    feat=a[list(FEATURES)].to_numpy(dtype=np.float64)
    valid_num = (np.isfinite(feat).all(axis=1) &
                 (feat>=0).all(axis=1) &
                 (feat<=4294967295).all(axis=1) &
                 (feat==np.floor(feat)).all(axis=1))
    good = valid_num & a['class'].isin([0,1]).to_numpy() & (a.NumberOfSections.between(1,96).to_numpy()) & (a.SizeOfOptionalHeader>=96).to_numpy()
    keep=arch.to_numpy()&good
    vectors=a.loc[keep,list(FEATURES)].to_numpy(np.float32)
    result=pd.DataFrame(vectors,columns=FEATURES)
    if has_extra:
        for col in EXTRA:result[col]=a.loc[keep,col].to_numpy(dtype=float)
    result['class']=a.loc[keep,'class'].astype(int).to_numpy()
    return result, {'total':len(a),'unsupported':int((~arch).sum()),
                    'invalid':int((arch.to_numpy()&~good).sum())}


def prepare_external(path, reference=None, reference_sha=None,include_extra=False):
    """Deduplicate vectors and exclude every used source. An explicitly
    supplied reference is used only for the reproducible two-source training."""
    raw, input_sha=_read(path,include_extra=include_extra)
    if reference is not None:
        refs=[(Path(reference), reference_sha or metadata()['source_sha256'])]
    else:
        m=metadata()
        entries=m.get('reference_sets')
        refs=[(ROOT/'data'/item['filename'],item['sha256']) for item in entries] if entries else [(ROOT/'data'/'ClaMP_Raw-5184.csv',reference_sha or m['source_sha256'])]
    frames=[];verified=[]
    for ref,expected in refs:
        try:base,actual=_read(ref)
        except FileNotFoundError as e:raise ValueError(f'Нет контрольной таблицы data/{ref.name}. Восстановите файл.') from e
        if actual!=expected:
            raise ValueError(f'Контрольная сумма {ref.name} не совпадает. Проверка пересечений невозможна.')
        baseline,_=_valid(base)
        if baseline.empty:raise ValueError('Исходная выборка для проверки пересечений пуста.')
        frames.append(baseline)
        verified.append({'filename':ref.name,'sha256':actual})
    baseline=pd.concat(frames,ignore_index=True)
    a,stats=_valid(raw)
    cols=list(FEATURES)
    # First remove conflicting labels; then remove repeated vectors.
    conflict=a.groupby(cols,sort=False)['class'].transform('nunique')>1
    stats['conflicting']=int(conflict.sum())
    a=a.loc[~conflict].copy()
    old=len(a)
    a=a.drop_duplicates(subset=cols)
    stats['duplicates']=old-len(a)
    # No overlap with training, validation, test, or discarded ambiguous vectors.
    known=pd.MultiIndex.from_frame(baseline[cols].drop_duplicates())
    overlap=pd.MultiIndex.from_frame(a[cols]).isin(known)
    stats['overlap']=int(overlap.sum())
    a=a.loc[~overlap]
    y=a['class'].to_numpy(dtype=int)
    X=a[cols].to_numpy(dtype=np.float32)
    if include_extra and set(EXTRA).issubset(a.columns):
        z=a[list(EXTRA)].to_numpy(float)
        if np.isfinite(z).all() and (z>=0).all() and (z<=4294967295).all() and (z==np.floor(z)).all():
            X=a[list(FEATURES32)].to_numpy(float)
    stats['hgb_available']=X.shape[1]==32
    stats.update(evaluated=len(y),benign=int((y==0).sum()),malicious=int((y==1).sum()),
                 input_sha256=input_sha,reference_sha256=verified[0]['sha256'],reference_sets=verified,dataset=Path(path).name)
    if not stats['evaluated']:
        raise ValueError(f"Нет новых допустимых записей. Совпадений с использованными наборами: {stats['overlap']}; неподдерживаемых: {stats['unsupported']}; неверных: {stats['invalid']}.")
    if min(stats['benign'],stats['malicious']) == 0:
        raise ValueError('После исключения повторов и пересечений должны остаться оба класса (0 и 1).')
    return X,y,stats


def _pct(a,b):
    return round(a*100/b,2) if b else 'н/д'


def metric_row(name,y,p,threshold,elapsed,cpu,rss):
    p=np.asarray(p,dtype=float)
    if p.shape!=y.shape or not np.isfinite(p).all() or not ((p>=0)&(p<=1)).all():
        raise ValueError('Модель вернула некорректные оценки.')
    pred=p>=threshold
    tp=int(((y==1)&pred).sum());fp=int(((y==0)&pred).sum())
    tn=int(((y==0)&~pred).sum());fn=int(((y==1)&~pred).sum())
    return (name,tp,fp,fn,tn,_pct(tp+tn,len(y)),_pct(tp,tp+fp),_pct(tp,tp+fn),
            _pct(2*tp,2*tp+fp+fn),_pct(fp,fp+tn),
            round(float(roc_auc_score(y,p)),5),round(float(average_precision_score(y,p)),5),
            threshold,round(elapsed,3),round(cpu,3),round(rss,3))


def run_external(path):
    import psutil
    m=metadata()
    X,y,stats=prepare_external(path,reference_sha=m['source_sha256'],include_extra=True)
    curves={};rows=[]
    # Reuse the same frozen models and thresholds. Warm each path; report
    # median of 3 numerical batches, excluding file I/O and extraction.
    from statistics import median
    process=psutil.Process()
    thresholds=dict(m['thresholds'])
    names=['LightGBM','XGBoost','Ансамбль ML']+([HGB_NAME] if stats['hgb_available'] else [])
    for name in names:
        selection=None if name=='Ансамбль ML' else name
        def score():
            if name==HGB_NAME:return predict_hgb(X)
            scores,tt=predict_batch(X[:,:22],selection);return scores[name],float(tt[name])
        score()
        elapsed=[];cpu=[]
        for _ in range(3):
            start=time.perf_counter_ns();cp=time.thread_time_ns()
            p,t=score()
            elapsed.append((time.perf_counter_ns()-start)/1e6)
            cpu.append((time.thread_time_ns()-cp)/1e6)
        thresholds[name]=t
        rows.append(list(metric_row(name,y,p,t,
                                    median(elapsed),median(cpu),process.memory_info().rss/2**20)))
        fpr,tpr,_=roc_curve(y,p)
        pr,rec,_=precision_recall_curve(y,p)
        # Preserve metrics exactly; reduce only display points.
        def thin(x,z):
            ix=np.linspace(0,len(x)-1,min(len(x),2000),dtype=int)
            return x[ix].tolist(),z[ix].tolist()
        xx,yy=thin(fpr,tpr);rr,pp=thin(rec,pr)
        curves[name]={'roc_fpr':xx,'roc_tpr':yy,'pr_recall':rr,'pr_precision':pp}
    return {'rows':rows,'stats':stats,'curves':curves,'thresholds':thresholds,
            'model_hashes':{**m['files'],**({'hgb32.json':hashlib.sha256((ROOT/'models'/'hgb32.json').read_bytes()).hexdigest()} if stats['hgb_available'] else {})},'model_revision':'ML-R2 + ML-R3' if stats['hgb_available'] else m.get('model_revision','ML-R1'),'schema':m['schema'],
            'note':'Только ML на числовых признаках. Совпадения с ClaMP/Yousuf исключены. Для итогового файла дополнительно выполнена предварительная проверка пересечений с наборами Moreira; см. архивный протокол. Для произвольного CSV независимость источника не доказана. Время — медиана трёх прогретых вычислений на числовых векторах; не включает чтение файлов и извлечение признаков.'}


def save_protocol(result):
    stamp=datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    folder=ROOT/'results'/('external_ml_'+stamp)
    folder.mkdir(parents=True,exist_ok=False)
    with (folder/'metrics.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f,delimiter=';');w.writerow(HEADERS);w.writerows(result['rows'])
    (folder/'protocol.json').write_text(json.dumps({k:v for k,v in result.items() if k!='rows'},ensure_ascii=False,indent=2),encoding='utf-8')
    return folder
