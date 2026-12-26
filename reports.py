import csv

def save_csv(path, headers, rows):
    with open(path,'x',encoding='utf-8-sig',newline='') as f:
        writer=csv.writer(f,delimiter=';')
        writer.writerow(headers);writer.writerows(rows)

def save_pdf(path, headers, rows):
    from PySide6.QtGui import QTextDocument, QPdfWriter, QPageSize
    from html import escape
    from pathlib import Path
    from datetime import date
    from research import HEADERS
    from evaluation import SAFE_HEADERS, PERF_HEADERS
    from functional import FUNCTION_HEADERS
    from ml_report import HEADERS as ML_HEADERS
    if Path(path).exists(): raise FileExistsError()
    e=lambda v:escape(str(v))
    def table(headers,rows):
        def tr(row,head=False):
            tag='th' if head else 'td'
            return '<tr>'+''.join(f'<{tag} style="padding:5px; border:1px solid #ccd5de">'+e(v)+f'</{tag}>' for v in row)+'</tr>'
        return '<table cellspacing="0" cellpadding="4" width="100%"><thead>'+tr(headers,True)+'</thead>'+''.join(tr(row) for row in rows)+'</table>'
    def bars(items):
        return ''.join(f'<p>{e(n)} — {e(v)}%<br/>'+'<span style="color:#116b72">'+ '█'*round(v/5)+'</span></p>' for n,v in items if isinstance(v,(int,float)))
    title='Журнал и результаты проверки'
    note='Результат правила не доказывает заражение. Имена и пути скрыты.'
    if headers==HEADERS:
        title='Сравнение методов на 96 учебных примерах'
        note='9 серий по 4 прохода после прогрева. Только встроенная база. Синтетический тест не измеряет обнаружение реальных вирусов.'
        body=table([headers[i] for i in [0,5,6,7,8]],[[r[i] for i in [0,5,6,7,8]] for r in rows])
        body+='<h3>Recall, %</h3>'+bars([(r[0],r[7]) for r in rows])
        body+=table([headers[i] for i in [0,1,2,3,4]],[[r[i] for i in [0,1,2,3,4]] for r in rows])
        body+='<h3>Производительность</h3>'+table(headers[:1]+headers[9:],[(r[0],*r[9:]) for r in rows])
        body+='<p>CPU — время потока; RSS — снимок памяти всего приложения. TP — верный сигнал; FP — ложная тревога; FN — пропуск сигнала; TN — верное отсутствие сигнала.</p>'
    elif headers==SAFE_HEADERS:
        title='Независимая проверка безопасных файлов'
        note='Метки заданы пользователем. FPR = FP / (FP + TN). Пропуски исключены из знаменателя. Recall и F1 для выборки без положительных примеров не оцениваются. Подпись отключена.'
        body=table(headers[:7], [r[:7] for r in rows])+'<h3>Доля ложных тревог</h3>'+bars([(r[0],r[6]) for r in rows])
        body+=table(headers[:1]+headers[7:],[(r[0],*r[7:]) for r in rows])
    elif headers==PERF_HEADERS:
        title='Масштабирование по числу файлов'
        note='Текстовые файлы по 64 КиБ, 5 серий после прогрева. Только встроенная база, подпись отключена. RSS — память процесса, не пик.'
        body=''.join(f'<h3>{n} файлов</h3>'+table([headers[i] for i in (0,2,3,4,5,6)],[[r[i] for i in (0,2,3,4,5,6)] for r in rows if r[1]==n]) for n in (8,32,128))
    elif headers==FUNCTION_HEADERS:
        title='Функциональные испытания'
        passed=sum(r[4]=='Пройден' for r in rows)
        note=f'Пройдено: {passed} из {len(rows)}. Использованы безопасные временные образцы. Журнал пользователя не изменён.'
        body=table(headers,rows)
    elif headers==ML_HEADERS:
        title='Оценка моделей машинного обучения'
        note='Только PE32 x86, готовые числовые признаки. Состав и происхождение выборки фиксируются в протоколе исследования. Ансамбль ML не равен полной гибридной проверке.'
        body=table(headers[:5],[r[:5] for r in rows])
        body+='<h3>Метрики качества</h3>'+table([headers[0],*headers[5:13]],[[r[0],*r[5:13]] for r in rows])
        body+='<h3>Затраты ресурсов</h3>'+table([headers[0],*headers[13:]],[[r[0],*r[13:]] for r in rows])
    else:
        body=table(headers,rows)
    doc=QTextDocument();doc.setDefaultStyleSheet('body {font-family: Arial; font-size: 10pt; color:#152b40;} h2 {color:#116b72;} th {background:#dce7ee;} h3 {color:#116b72;}')
    doc.setHtml(f'<h2>CyberGuard 1.0</h2><h3>{e(title)}</h3><p>Дата отчёта: {date.today():%d.%m.%Y}</p><p>{e(note)}</p>'+body)
    pdf=QPdfWriter(path);pdf.setTitle('CyberGuard 1.0 — '+title);pdf.setPageSize(QPageSize(QPageSize.PageSizeId.A4))
    doc.print_(pdf);del pdf
    if not Path(path).stat().st_size: raise OSError()
