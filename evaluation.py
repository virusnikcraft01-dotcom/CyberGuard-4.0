"""Независимая выборка известных безопасных локальных файлов и нагрузочный тест."""
from pathlib import Path
from tempfile import TemporaryDirectory
from statistics import median
from time import perf_counter_ns, thread_time_ns
import psutil
from scanner import MODES, RULE_MODES, inspect

SAFE_HEADERS=['Метод','Всего','Проверено','FP','TN','Пропуск','FPR, %','Время, мс','RSS, МиБ','Импорт SHA-256']
PERF_HEADERS=['Метод','Файлов','Объём, МиБ','Медиана, мс','CPU, мс','МиБ/с','RSS, МиБ','Повторы']

def benign(paths, hashes, limit):
    # Одинаковый набор, только явно выбранные пользователем безопасные файлы.
    paths=tuple(dict.fromkeys(Path(p) for p in paths))
    if not paths or len(paths)>200:
        raise ValueError('Выберите от 1 до 200 известных безопасных файлов.')
    proc=psutil.Process()
    out=[]
    for mode,name in enumerate(MODES):
        start=perf_counter_ns()
        fp,tn,skip=0,0,0
        for p in paths:
            status,_=inspect(p,mode,limit=limit,imported=hashes)
            if status=='Пропуск': skip+=1
            elif status=='Без сигналов': tn+=1
            else: fp+=1
        checked=fp+tn
        out.append((name,len(paths),checked,fp,tn,skip,round(fp/checked*100,2) if checked else 'н/д',
                    round((perf_counter_ns()-start)/1e6,3), round(proc.memory_info().rss/2**20,3),
                    len(hashes) if mode in (0,2,5) else 0))
    return out

def performance():
    proc=psutil.Process()
    out=[]
    # Только текст, 64 КиБ каждый объект. Разные размеры набора, 5 серий после прогрева.
    with TemporaryDirectory() as d:
        files=[]
        for i in range(128):
            p=Path(d)/f'{i}.txt'
            p.write_bytes((f'Office document {i:03d}\n'.encode()*4096)[:65536])
            files.append(p)
        for count in (8,32,128):
            runs=[[] for _ in RULE_MODES]
            mib=count*65536/2**20
            for iteration in range(6):
                for k in range(3):
                    mode=(iteration+k)%3
                    start=perf_counter_ns();cpu=thread_time_ns()
                    for p in files[:count]:
                        if inspect(p,mode)[0]!='Без сигналов':
                            raise OSError('Контрольный текст не прошёл проверку.')
                    elapsed=(perf_counter_ns()-start)/1e6
                    cpu=(thread_time_ns()-cpu)/1e6
                    if iteration:
                        runs[mode].append((elapsed,cpu,proc.memory_info().rss/2**20))
            for name,run in zip(RULE_MODES,runs):
                ms,cpu,rss=(median(v[j] for v in run) for j in range(3))
                out.append((name,count,mib,round(ms,3),round(cpu,3) if cpu else 'н/д',
                            round(1000*mib/ms,2) if ms else 'н/д',round(rss,3),5))
    return out
