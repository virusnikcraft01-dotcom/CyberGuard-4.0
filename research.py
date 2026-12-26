"""Детерминированный тест правил. Метка 1 = ожидается предупреждение."""
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter_ns, thread_time_ns
import random
import psutil
from scanner import RULE_MODES as MODES, inspect, MARKER

HEADERS = ['Метод','TP','FP','FN','TN','Accuracy, %','Precision, %','Recall, %','F1, %','Время, мс','CPU потока, мс','RSS, МиБ','Повторы']

def cases():
    # Только безвредные данные. Три копии метки, две из них с неверным форматом.
    yield 'marker.txt', MARKER, True
    yield 'marker.pdf', MARKER, True
    yield 'marker.png', MARKER, True
    for ext in ('pdf','png','jpg','jpeg'):
        yield 'blank.'+ext, b'', True
        yield 'wrong.'+ext, b'Text sample '+ext.encode(), True
    yield 'document.txt', b'MZ sample text', True
    for i in range(36):
        yield f'control{i}.pdf', b'Office sample '+bytes([i])*((i+1)*128), True
    for i in range(48):
        yield str(i)+'.txt', b'Office sample '+bytes([65+i])*(1<<(i%12)), False

def pct(x,y):
    return round(100*x/y,2) if y else '—'

def experiment(repeats=9):
    proc = psutil.Process()
    results = [[] for _ in MODES]
    rng = random.Random(37)
    with TemporaryDirectory() as folder:
        items = []
        for name, content, expected in cases():
            path = Path(folder)/name
            path.write_bytes(content)
            items.append((path,expected))
        for iteration in range(-1,repeats):
            rng.shuffle(items)
            for k in range(3):
                mode = (iteration+k)%3
                batch = 4
                t = perf_counter_ns()
                cpu = thread_time_ns()
                for sample in range(batch):
                    tp = fp = fn = tn = 0
                    for path, target in items:
                        status,_ = inspect(path,mode)
                        if status == 'Пропуск':
                            raise OSError('Пример недоступен')
                        positive = status != 'Без сигналов'
                        if target:
                            if positive: tp += 1
                            else: fn += 1
                        elif positive: fp += 1
                        else: tn += 1
                elapsed = (perf_counter_ns()-t)/1e6/batch
                used = (thread_time_ns()-cpu)/1e6/batch
                if iteration >= 0:
                    results[mode].append((tp,fp,fn,tn,elapsed,used,proc.memory_info().rss/2**20))
    rows = []
    for name,runs in zip(MODES,results):
        tp,fp,fn,tn = runs[0][:4]
        if any(run[:4]!=runs[0][:4] for run in runs):
            raise OSError('Нестабильные результаты')
        rows.append((name,tp,fp,fn,tn,pct(tp+tn,len(items)),pct(tp,tp+fp),
                     pct(tp,tp+fn),pct(2*tp,2*tp+fp+fn),
                     *(round(median(r[j] for r in runs),3) for j in (4,5,6)),repeats))
    return [r[:10]+("н/д",)+r[11:] if r[10]==0 else r for r in rows]
