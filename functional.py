"""Функциональные испытания на временных безвредных данных."""
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
import hashlib
from scanner import inspect, scan, MARKER
from signatures import parse, Signatures, parse_bytes
from database import Journal

FUNCTION_HEADERS = ['№','Сценарий','Ожидается','Получено','Итог']

def functional():
    """Каждый сценарий фиксирует фактический результат, не меняет журнал пользователя."""
    rows = []
    with TemporaryDirectory(prefix='cyberguard_test_') as tmp:
        root = Path(tmp)
        samples = root/'samples'
        samples.mkdir()
        normal = samples/'ordinary.txt'
        normal.write_text('Safe academic test', encoding='utf-8')
        marker = samples/'marker.txt'
        marker.write_bytes(MARKER)
        mismatch = samples/'wrong.pdf'
        mismatch.write_text('Plain text, not PDF', encoding='utf-8')
        empty = root/'empty.txt'
        empty.touch()
        too_big = root/'large.txt'
        with too_big.open('wb') as stream:
            stream.truncate(8*1024**2+1)
        def record(name, expected, action):
            try:
                actual = str(action())
                result = 'Пройден' if actual == expected else 'Ошибка'
            except Exception as exc:
                actual = f'Исключение: {type(exc).__name__}'
                result = 'Ошибка'
            rows.append((len(rows)+1,name,expected,actual,result))
        record('Обычный текст','Без сигналов',lambda:inspect(normal,2)[0])
        record('Учебный SHA-256','Контроль',lambda:inspect(marker,0)[0])
        record('Учебный маркер в комб. режиме','Контроль',lambda:inspect(marker,2)[0])
        record('Неверное расширение','Средний',lambda:inspect(mismatch,1)[0])
        record('Пустой текст','Без сигналов',lambda:inspect(empty,2)[0])
        record('Отсутствующий файл','Пропуск',lambda:inspect(root/'missing.txt',2)[0])
        record('Превышение лимита размера','Пропуск',lambda:inspect(too_big,2,limit=8)[0])
        record('Проверка папки','3 объекта',lambda:f'{len(scan(samples,2,Event())[0])} объекта')
        stop = Event()
        stop.set()
        record('Остановка обхода','Остановлено',lambda:scan(samples,2,stop)[1])
        def unchanged():
            before = normal.read_bytes()
            inspect(normal,2)
            return 'Не изменён' if before==normal.read_bytes() else 'Изменён'
        record('Файл после проверки','Не изменён',unchanged)
        digest = hashlib.sha256(normal.read_bytes()).hexdigest()
        valid = root/'valid.txt'
        valid.write_text(digest+'\n'+digest.upper()+'\n# duplicate\n',encoding='utf-8')
        invalid = root/'invalid.txt'
        invalid.write_text('invalid',encoding='utf-8')
        record('Импорт и удаление повторов','1 хеш',lambda:f'{len(parse(valid))} хеш')
        def reject():
            try:
                parse(invalid)
            except ValueError:
                return 'Отклонён'
            return 'Принят'
        record('Неверный формат SHA-256','Отклонён',reject)
        record('Совпадение с импортом','Высокий',lambda:inspect(normal,2,imported={digest})[0])
        journal = Journal(root/'test.sqlite3')
        try:
            sig = Signatures(journal.db)
            sig.replace({digest})
            record('Приоритет SHA-256 в гибриде','Высокий',lambda:inspect(normal,5,imported={digest})[0])
            record('ML не применяется к TXT','Пропуск',lambda:inspect(normal,3)[0])
            record('XGBoost не применяется к TXT','Пропуск',lambda:inspect(normal,4)[0])
            record('HistGradientBoosting не применяется к TXT','Пропуск',lambda:inspect(normal,6)[0])
            record('Гибрид без PE','Без сигналов',lambda:inspect(normal,5)[0])
            def check_hgb():
                import numpy as np
                from hgb_runtime import predict, ROOT
                with np.load(ROOT/'models'/'holdout32.npz',allow_pickle=False) as d:p,t=predict(d['X'][:5])
                return '5 оценок' if len(p)==5 and np.isfinite(p).all() and (p>=0).all() and (p<=1).all() else 'Ошибка'
            record('ML-R3: числовая оценка','5 оценок',check_hgb)
            record('Обновление источника (имитация)','1 хеш',lambda:(sig.update('https://approved.invalid/list.txt',lambda url:{digest}),f'{len(sig.values())} хеш')[1])
            def unavailable():
                previous=sig.values(); previous_meta=sig.info()
                def fail(url):raise OSError('Недоступно')
                try:sig.update('https://approved.invalid/list.txt',fail)
                except OSError:pass
                return 'Сохранена' if sig.values()==previous and sig.info()==previous_meta else 'Изменена'
            record('Недоступность источника (имитация)','Сохранена',unavailable)
            def invalid_update():
                previous=sig.values()
                def fail(url):return parse_bytes(b'invalid')
                try:sig.update('https://approved.invalid/list.txt',fail)
                except ValueError:pass
                return 'Сохранена' if sig.values()==previous else 'Изменена'
            record('Некорректный ответ источника','Сохранена',invalid_update)
            record('Дата базы записана','Есть',lambda:'Есть' if sig.info().get('updated') else 'Нет')
            record('Очистка импорта','0 хешей',lambda:(sig.replace(set()),f'{len(sig.values())} хешей')[1])
            row = ('Объект 0001','Комбинированный','Без сигналов','Правила не сработали')
            record('Запись и чтение журнала','1 запись',lambda:(journal.save([row]),f'{len(journal.recent())} запись')[1])
            record('Очистка журнала','0 записей',lambda:(journal.clear(),f'{len(journal.recent())} записей')[1])
        finally:
            journal.db.close()
    return rows
