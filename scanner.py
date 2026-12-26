"""Локальная проверка без запуска и изменения выбранных объектов."""
import hashlib
import os
import stat
from pathlib import Path

RULE_MODES = ['Сигнатурный', 'Эвристический', 'Комбинированный (правила)']
MODES = RULE_MODES + ['LightGBM', 'XGBoost', 'Гибрид (правила + ML)', 'HistGradientBoosting (32)']
ML_ONLY = (3,4,6)
MARKER = b'CyberGuard test marker 1'
BASE = {hashlib.sha256(MARKER).hexdigest()}
SIZE = 64 * 1024**2
MAGIC = {'.pdf': b'%PDF-', '.png': b'\x89PNG\r\n\x1a\n', '.jpg': b'\xff\xd8',
         '.jpeg': b'\xff\xd8', '.exe': b'MZ', '.dll': b'MZ'}

def linked(info):
    return stat.S_ISLNK(info.st_mode) or bool(getattr(info, 'st_file_attributes', 0) & 1024)

from analysis_pe import entropy, describe, signature
from pe_features import extract
from hgb_runtime import extract32,predict as predict_hgb,NAME as HGB_NAME
from ml_runtime import evaluate_features, ModelUnavailable

def inspect(path, mode, details=None, verify=False, limit=64, imported=frozenset()):
    info = {} if details is None else details
    try:
        meta = path.lstat()
        if linked(meta) or not stat.S_ISREG(meta.st_mode):
            return 'Пропуск', 'Ссылка или специальный объект'
        maximum = limit*1024**2
        if meta.st_size>maximum:
            return 'Пропуск', f'Размер более {limit} МиБ'
        with path.open('rb') as f:
            opened=os.fstat(f.fileno())
            if not stat.S_ISREG(opened.st_mode) or (opened.st_dev,opened.st_ino,opened.st_size,opened.st_mtime_ns)!=(meta.st_dev,meta.st_ino,meta.st_size,meta.st_mtime_ns):
                return 'Пропуск','Объект изменился до чтения'
            data = f.read(meta.st_size+1)
            final=os.fstat(f.fileno())
            if (final.st_size,final.st_mtime_ns,final.st_ino)!=(opened.st_size,opened.st_mtime_ns,opened.st_ino):
                return 'Пропуск','Файл изменился при чтении'
        if len(data)!=meta.st_size:
            return 'Пропуск','Размер изменился'
        info['Размер'] = f'{len(data)} байт'
        use_hash=mode in (0,2,5)
        use_rules=mode in (1,2,5)
        use_ml=mode in (3,4,5,6)
        digest = hashlib.sha256(data).hexdigest() if use_hash else None
        match = digest in BASE
        external = digest in imported
        info['Импортированный список'] = 'Совпадение' if external else ('Отключён' if not use_hash else 'Нет совпадения')
        info['Учебная база'] = 'Отключена' if not use_hash else ('Совпадение' if match else 'Нет совпадения')
        reasons = []
        score = 0
        if use_rules:
            ext = path.suffix.lower()
            if ext in MAGIC and not data.startswith(MAGIC[ext]):
                score += 2
                reasons.append('Формат не совпадает с расширением')
            if data.startswith(b'MZ') and ext in {'.txt','.pdf','.docx','.jpg','.png'}:
                score += 3
                reasons.append('MZ у документа')
            if ext in {'.exe','.scr','.cmd','.bat','.js','.vbs','.ps1'} and Path(path.stem).suffix.lower() in {'.pdf','.jpg','.txt','.doc','.docx','.png'}:
                score += 4
                reasons.append('Двойное расширение')
            h = entropy(data[:262144])
            info['Энтропия первых 256 КиБ'] = f'{h:.3f} бит/байт' if data else 'Нет данных'
            pe = describe(data)
            if pe:
                kind,arch,count,wx,broken = pe
                info['Формат'] = f'{kind} / {arch}'
                info['Секций'] = str(count)
                info['С записью и исполнением'] = str(wx)
                info['Вне границ файла'] = str(broken)
                if broken:
                    score += 3
                    reasons.append('Секция вне файла')
                if wx:
                    score += 2
                    reasons.append('Запись и исполнение в секции')
                if h>7.5 and score:
                    score += 1
                    reasons.append('Высокая энтропия PE')
                state = signature(path,info) if verify else 'Отключена'
                info['Подпись Windows'] = state
                if state=='Хеш не совпадает':
                    score += 4
                    reasons.append('Нарушена целостность подписи')
            elif ext in {'.exe','.dll'} and data.startswith(b'MZ'):
                score += 2
                reasons.append('Не распознана структура PE')
            info['Баллы эвристики'] = str(score)
        ml_hit=False
        ml_error=False
        ml_missing=''
        if use_ml:
            vector=extract32(data) if mode==6 else extract(data)
            if vector is None:
                ml_missing='Нет поддерживаемого PE32 x86'
            else:
                try:
                    model={3:"LightGBM",4:"XGBoost",5:"Ансамбль ML",6:HGB_NAME}[mode]
                    if mode==6:
                        p,t=predict_hgb([vector]); scores={model:(float(p[0]),t)}
                    else:scores=evaluate_features(vector,model)
                    for name,(value,threshold) in scores.items():
                        info[name]=f'{value:.3f} (порог {threshold:.3f})'
                    value,threshold=scores[model]
                    ml_hit=value>=threshold
                    info['ML — решение']='Предупреждение' if ml_hit else 'Ниже порога'
                    info['ML — область']='PE32 x86; '+('ML-R3, 32 признака' if mode==6 else 'ML-R2, 22 признака')+'; оценка требует проверки'
                except ModelUnavailable as exc:
                    ml_error=True
                    ml_missing=str(exc)
            if ml_missing:
                info['ML — состояние']=ml_missing
        after = path.stat()
        if (after.st_mtime_ns,after.st_size,after.st_ino)!=(meta.st_mtime_ns,meta.st_size,meta.st_ino):
            return 'Пропуск','Файл изменился'
        if external:
            return 'Высокий','Совпадение с импортированным SHA-256' + ((' / '+' / '.join(reasons)) if reasons else '')
        if match:
            return 'Контроль','Учебный SHA-256' + ((' / '+' / '.join(reasons)) if reasons else '')
        if (mode in ML_ONLY and ml_missing) or (mode==5 and ml_error and not score):
            return 'Пропуск',ml_missing
        if ml_hit:
            reasons.append('Оценка ML выше порога (требуется проверка)')
        if score or ml_hit:
            return ('Высокий' if score>=4 else 'Средний'), ' / '.join(reasons)
        if mode==5 and ml_missing:
            return 'Без сигналов','Правила не сработали; ML: '+ml_missing
        return 'Без сигналов',('Оценка ML ниже порога' if mode in ML_ONLY else 'Правила не сработали; оценка ML ниже порога' if mode==5 else 'Правила не сработали')
    except OSError:
        return 'Пропуск','Ошибка чтения'

def scan(path, mode, stop, cards=None, verify=False, limit=64, imported=frozenset(),progress=None):
    todo = [Path(path)]
    rows = []
    checked=skipped=0
    def add(status, reason):
        nonlocal checked,skipped
        rows.append((f'Объект {len(rows)+1:04}', MODES[mode], status, reason))
        if status=='Пропуск':skipped+=1
        else:checked+=1
        if progress and (len(rows)==1 or len(rows)%10==0):progress(checked,skipped,len(todo))
    while todo and not stop.is_set():
        if len(rows) >= 5000:
            return rows, 'Лимит 5000 объектов'
        p = todo.pop()
        try:
            meta = p.lstat()
            if stat.S_ISDIR(meta.st_mode) and not linked(meta):
                with os.scandir(p) as items:
                    for entry in items:
                        if stop.is_set():
                            break
                        if len(todo) >= 10000:
                            return rows, 'Лимит очереди обхода'
                        todo.append(Path(entry.path))
            else:
                card = {}
                add(*inspect(p, mode, card, verify, limit, imported))
                if cards is not None:
                    cards[len(rows)-1] = card
        except OSError:
            add('Пропуск', 'Объект недоступен')
    return rows, 'Остановлено' if stop.is_set() else 'Завершено'
