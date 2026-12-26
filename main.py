import sys
import threading
import sqlite3
from pathlib import Path
from PySide6.QtCore import QThread, Signal, QTimer, Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (QApplication, QCheckBox, QWidget, QLabel, QPushButton, QComboBox,
    QVBoxLayout, QHBoxLayout, QListWidget, QStackedWidget, QTableWidget,
    QTableWidgetItem, QHeaderView, QAbstractItemView, QProgressBar, QMessageBox, QFileDialog, QLineEdit)
from scanner import MODES, RULE_MODES, scan
from processes import snapshot
from database import Journal
from research import experiment, HEADERS
from reports import save_csv, save_pdf
from styles import STYLE
from signatures import Signatures, parse, fetch_hashes
from evaluation import benign, performance, SAFE_HEADERS, PERF_HEADERS
from chart import Bars
from functional import functional, FUNCTION_HEADERS
from ml_report import HEADERS as ML_HEADERS, read_metrics, run_holdout, curves as saved_curves
from external_ml import run_external, save_protocol
from ml_runtime import metadata, ModelUnavailable
from curve import CurvePlot

HEAD = ['Объект','Режим','Результат','Основание']
HISTORY = ['Время'] + HEAD
TEST = HEADERS

class Worker(QThread):
    ready = Signal(object, str)
    progress = Signal(int,int,int)
    def __init__(self, path, mode):
        super().__init__()
        self.path, self.mode = path, mode
        self.stop = threading.Event()
        self.cards = {}
        self.verify = False
        self.limit = 64
        self.imported = frozenset()
    def run(self):
        try:
            rows, message = scan(self.path, self.mode, self.stop, self.cards, self.verify, self.limit, self.imported,self.progress.emit)
        except Exception:
            rows, message = [], 'Ошибка проверки'
        self.ready.emit(rows, message)

def label(text, style='note'):
    w = QLabel(text)
    w.setObjectName(style)
    w.setWordWrap(True)
    return w

def button(layout, caption, fn, primary=False):
    w = QPushButton(caption)
    if primary:
        w.setObjectName('primary')
    w.clicked.connect(lambda checked=False: fn())
    layout.addWidget(w)
    return w

def table(layout, headers):
    w = QTableWidget(0,len(headers))
    w.setHorizontalHeaderLabels(headers)
    w.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
    w.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
    w.setAlternatingRowColors(True)
    w.setShowGrid(False)
    w.verticalHeader().hide()
    w.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
    w.horizontalHeader().setDefaultAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
    w.horizontalHeader().setStretchLastSection(True)
    w.verticalHeader().setDefaultSectionSize(39)
    w.setHorizontalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
    if headers[0] == 'PID':
        w.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
    def show_details(i,j):
        values=[]
        for k in range(w.columnCount()):
            header=w.horizontalHeaderItem(k);item=w.item(i,k)
            if header is not None and item is not None and not w.isColumnHidden(k):
                values.append(header.text()+'   '+item.text())
        if values:QMessageBox.information(w,'Подробности',chr(10).join(values))
    w.cellDoubleClicked.connect(show_details)
    layout.addWidget(w,1)
    return w

def fill(w, rows):
    colors = {'Пройден':'#83e1bd','Ошибка':'#ff868c','Высокий':'#ff868c','Средний':'#ffd383','Контроль':'#7eddec','Пропуск':'#adb6cb'}
    w.setUpdatesEnabled(False)
    w.setRowCount(len(rows))
    for i, row in enumerate(rows):
        for j, value in enumerate(row):
            cell = QTableWidgetItem(str(value))
            cell.setToolTip(str(value))
            if value in colors:
                cell.setForeground(QColor(colors[value]))
            w.setItem(i,j,cell)
    w.setUpdatesEnabled(True)

class Trial(QThread):
    ready = Signal(object)
    def __init__(self, func=experiment):
        super().__init__()
        self.func=func
    def run(self):
        try:
            self.ready.emit(self.func())
        except Exception:
            self.ready.emit([])

class FeedTrial(QThread):
    ready=Signal(object,str)
    def __init__(self,url):
        super().__init__()
        self.url=url
    def run(self):
        try:self.ready.emit(fetch_hashes(self.url),'')
        except Exception:self.ready.emit(None,'Источник недоступен или формат некорректен. Старый список сохранён.')

class Window(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle('CyberGuard 1.0 — Локальный анализ файлов')
        self.setMinimumSize(980,650)
        self.resize(1170,730)
        self.db = Journal()
        self.signatures = Signatures(self.db.db)
        self.extra_rows=[]
        self.extra_headers=SAFE_HEADERS
        self.job = None
        self.results = []
        self.testrows = []
        layout = QHBoxLayout(self)
        layout.setContentsMargins(14,14,14,14)
        layout.setSpacing(12)
        sidebar = QWidget()
        sidebar.setObjectName('sidebar')
        sidebar.setFixedWidth(219)
        nav = QVBoxLayout(sidebar)
        nav.setContentsMargins(12,18,12,16)
        nav.setSpacing(8)
        nav.addWidget(label('CyberGuard','brand'))
        nav.addWidget(label('1.0  /  Локальный анализ','version'))
        self.menu = QListWidget()
        self.menu.setSpacing(1)
        self.menu.addItems(['Проверка','Процессы','Журнал событий','Исследование','Обзор','Настройки','Испытания','ML-исследование'])
        self.trial = None
        self.cards = {}
        nav.addWidget(self.menu,1)
        nav.addWidget(label('Локальный анализ','section'))
        nav.addWidget(label('Только чтение файлов.\nДанные остаются локально.','version'))
        layout.addWidget(sidebar)
        self.pages = QStackedWidget()
        layout.addWidget(self.pages,1)
        page = self.page('Проверка файлов','Файлы не запускаются. ML — только PE32 x86; другие форматы проверяются правилами.')
        bar = QHBoxLayout()
        page.addLayout(bar)
        self.mode = QComboBox()
        self.mode.addItems(MODES)
        self.mode.setCurrentIndex(2)
        self.mode.setToolTip('Гибрид — исследовательский режим. ML-модели только для PE32 x86.')
        bar.addWidget(self.mode)
        self.actions = [button(bar,'Выбрать файл',lambda:self.start(False),True),
                        button(bar,'Выбрать папку',lambda:self.start(True))]
        self.cancel = button(bar,'Остановить',self.abort)
        self.cancel.setEnabled(False)
        bar.addStretch()
        self.info = label('Выберите файл или папку examples для первой проверки.','stats')
        page.addWidget(self.info)
        self.scan_progress=QProgressBar();self.scan_progress.setTextVisible(False);self.scan_progress.setMaximumHeight(9);self.scan_progress.hide();page.addWidget(self.scan_progress)
        self.files = table(page,HEAD)
        self.files.cellDoubleClicked.disconnect()
        self.files.cellDoubleClicked.connect(self.card)
        page.addWidget(label('Двойной щелчок открывает карточку. Отсутствие срабатываний не гарантирует безопасность.'))
        self.export_buttons(page,HEAD,lambda:self.results)
        page = self.page('Мониторинг процессов','Обновление каждые 3 секунды. Имена и пути скрыты. Показатели нагрузки сами по себе не определяют угрозу.')
        self.load = label('Сбор данных…','stats')
        page.addWidget(self.load)
        self.proc = table(page,['PID','Родительский PID','Память, МиБ','Потоки'])
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.refresh)
        page = self.page('Журнал событий','Последние 5000 записей на этом компьютере. Номера объектов начинаются заново при каждой проверке.')
        filters=QHBoxLayout();page.addLayout(filters)
        self.history_search=QLineEdit();self.history_search.setPlaceholderText('Поиск по причине, режиму или статусу');filters.addWidget(self.history_search,1)
        self.history_status=QComboBox();self.history_status.addItems(['Все статусы','Высокий','Средний','Контроль','Без сигналов','Пропуск']);filters.addWidget(self.history_status)
        self.history = table(page,HISTORY)
        self.history_search.textChanged.connect(self.refresh_history)
        self.history_status.currentIndexChanged.connect(self.refresh_history)
        bar = self.export_buttons(page,HISTORY,self.filtered_history)
        button(bar,'Очистить журнал',self.clear)
        page = self.page('Сравнение методов','96 учебных примеров, из них 48 с контрольными признаками. Выберите метрику для сравнения. Используется только учебная база.')
        self.run_test = button(page,'Запустить 9 повторов',self.test,True)
        metric=QHBoxLayout()
        page.addLayout(metric)
        metric.addWidget(QLabel('График метрики'))
        self.metric_choice=QComboBox()
        self.metric_choice.addItems(['Accuracy','Precision','Recall','F1'])
        self.metric_choice.setCurrentIndex(2)
        self.metric_choice.currentIndexChanged.connect(self.update_metric)
        metric.addWidget(self.metric_choice)
        metric.addStretch()
        self.bars = []
        for mode in RULE_MODES:
            row = QHBoxLayout()
            page.addLayout(row)
            name = QLabel(mode)
            name.setFixedWidth(215)
            row.addWidget(name)
            meter = QProgressBar()
            meter.setRange(0,10000)
            meter.setValue(0)
            meter.setTextVisible(False)
            row.addWidget(meter)
            value = QLabel('—')
            value.setFixedWidth(150)
            row.addWidget(value)
            self.bars.append((meter,value))
        self.tests = table(page,[TEST[j] for j in (0,5,6,7,8,9)])
        self.counts = table(page,[TEST[j] for j in (0,1,2,3,4,10,11)])
        for grid in (self.tests,self.counts):
            grid.verticalHeader().setDefaultSectionSize(28)
            grid.setMinimumHeight(131)
        page.addWidget(label('9 серий по 4 прохода. CPU — время потока, RSS — память приложения. Тест проверяет только правила.'))
        self.export_buttons(page,TEST,lambda:self.testrows)
        page = self.page('Обзор','Последние 5000 записей локального журнала. Повторные проверки учитываются отдельно.')
        metrics = QHBoxLayout()
        metrics.setSpacing(10)
        self.metric_values=[]
        for title, color in [('Всего записей','#e9f1fb'),('Риск','#ffb18e'),('Учебный контроль','#78deea'),('Без сигналов','#83e1bd'),('Пропуски','#afbcd0')]:
            card=QWidget()
            card.setObjectName('metricCard')
            content=QVBoxLayout(card)
            content.setContentsMargins(14,13,14,13)
            content.addWidget(label(title,'metricCaption'))
            value=label('0','metricValue')
            value.setStyleSheet('color:'+color)
            content.addWidget(value)
            self.metric_values.append(value)
            metrics.addWidget(card,1)
        page.addLayout(metrics)
        page.addWidget(label('Распределение результатов','section'))
        self.overview = table(page,['Результат','Записей','Доля, %'])
        self.overview.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        page.addWidget(label('«Контроль» означает совпадение с учебным образцом. Сигналы требуют проверки.'))
        button(page,'Перейти к проверке',lambda:self.menu.setCurrentRow(0),True)
        page = self.page('Настройки','Параметры сохраняются в локальной базе. Изменения применяются к следующей проверке.')
        page.addWidget(label('Ограничение размера файла, МиБ'))
        self.limit = QComboBox()
        self.limit.addItems(['8','16','32','64'])
        self.limit.setCurrentIndex(3)
        page.addWidget(self.limit)
        self.signed = QCheckBox('Проверять подпись PE через PowerShell')
        page.addWidget(self.signed)
        page.addWidget(label('Для режимов с эвристическими правилами. Проверка доверия в Windows может обращаться к сети. На один файл отводится до 12 секунд.'))
        self.demo = QCheckBox('Режим демонстрации: скрыть PID и время событий на экране')
        self.demo.setChecked(True)
        page.addWidget(self.demo)
        self.db.db.execute('CREATE TABLE IF NOT EXISTS prefs (name TEXT PRIMARY KEY, value INTEGER)')
        saved = dict(self.db.db.execute('SELECT name,value FROM prefs'))
        self.demo.setChecked(bool(saved.get('demo',1)))
        self.limit.setCurrentText(str(saved.get('limit',64)))
        self.signed.setChecked(bool(saved.get('signed',0)))
        self.demo.toggled.connect(self.persist)
        self.signed.toggled.connect(self.persist)
        self.limit.currentIndexChanged.connect(self.persist)
        page.addWidget(label('Имена файлов, пути и учётные записи всегда скрыты в таблицах и отчётах. Время проверки сохраняется в локальном журнале и его экспорте.'))
        page.addWidget(label('Импортированные SHA-256', 'title'))
        self.hashinfo=label('', 'stats')
        page.addWidget(self.hashinfo)
        bar=QHBoxLayout()
        page.addLayout(bar)
        self.import_btn=button(bar,'Импорт TXT',self.import_hashes,True)
        self.reset_hash=button(bar,'Очистить импорт',self.clear_hashes)
        page.addWidget(label('Обновление из утверждённого HTTPS-источника (только TXT с SHA-256)', 'section'))
        feedbar=QHBoxLayout();page.addLayout(feedbar)
        self.feed_url=QLineEdit();self.feed_url.setPlaceholderText('HTTPS-адрес источника, утверждённого администратором');feedbar.addWidget(self.feed_url,1)
        self.update_btn=button(feedbar,'Обновить',self.update_hashes)
        self.feed_result=label('Нет настроенного источника. Локальный импорт работает без сети.');page.addWidget(self.feed_result)
        page.addWidget(label('Один SHA-256 на строку. Импорт заменяет предыдущий список; учебный маркер остаётся. Срабатывание по импортированному хешу требует проверки происхождения списка.'))
        page.addStretch()
        self.hash_summary()
        page=self.page('Независимые испытания','Проверка безопасных файлов, скорости и функциональных сценариев на учебных данных.')
        bar=QHBoxLayout();page.addLayout(bar)
        self.safe_btn=button(bar,'Выбрать безопасные файлы',self.safe_test,True)
        self.perf_btn=button(bar,'Тест производительности',self.perf_test)
        self.function_btn=button(bar,'Функциональные тесты',self.function_test)
        self.extra_note=label('Выберите эксперимент. Результаты можно сохранить в CSV или PDF.', 'stats')
        page.addWidget(self.extra_note)
        bar=QHBoxLayout();page.addLayout(bar)
        self.volume=QComboBox();self.volume.addItems(['8 файлов','32 файла','128 файлов'])
        self.volume.currentIndexChanged.connect(self.extra_chart)
        bar.addWidget(self.volume);bar.addStretch()
        self.volume.hide()
        self.graph=Bars();self.graph.setMaximumHeight(196);page.addWidget(self.graph)
        self.extra_table=table(page,SAFE_HEADERS)
        self.extra_table.cellDoubleClicked.disconnect()
        self.extra_table.cellDoubleClicked.connect(self.extra_details)
        bar=QHBoxLayout();page.addLayout(bar);bar.addStretch()
        for ext in ('CSV','PDF'):
            button(bar,'Сохранить '+ext,lambda e=ext:self.export(e,self.extra_headers,self.extra_rows))
        page.addWidget(label('FPR учитывает только прочитанные файлы. Нагрузка: 5 серий после прогрева; RSS относится ко всему приложению.'))
        page=self.page('Исследование ML','Оценка моделей на числовых признаках PE32 x86. Отложенная и внешняя выборки анализируются отдельно.')
        self.ml_note=label('Загрузка сведений…','stats');page.addWidget(self.ml_note)
        mlbar=QHBoxLayout();page.addLayout(mlbar)
        self.ml_run=button(mlbar,'Повторить измерение на тесте',self.start_ml,True)
        self.ml_view=QComboBox();self.ml_view.addItems(['Метрики качества','Матрицы ошибок','Скорость и память']);mlbar.addWidget(self.ml_view)
        self.ml_view.currentIndexChanged.connect(self.render_ml)
        self.curve_choice=QComboBox();self.curve_choice.addItems(['ROC','Precision–Recall']);mlbar.addWidget(self.curve_choice)
        external_bar=QHBoxLayout();page.addLayout(external_bar)
        self.external_run=button(external_bar,'Проверить внешний CSV',self.start_external)
        self.final_run=button(external_bar,'Итоговый тест (176)',self.start_final)
        external_bar.addWidget(label('CSV с метками 0/1. Для ML-R3 нужны 32 признака.'))
        self.ml_table=table(page,[ML_HEADERS[i] for i in (0,5,6,7,8,9,10,11)])
        self.ml_table.verticalHeader().setDefaultSectionSize(34)
        self.ml_table.setMinimumHeight(150)
        self.ml_plot=CurvePlot();self.ml_plot.setMinimumHeight(150);page.addWidget(self.ml_plot,1)
        self.curve_choice.currentTextChanged.connect(self.ml_plot.change)
        self.export_buttons(page,ML_HEADERS,lambda:self.ml_rows)
        page.addWidget(label('Ансамбль ML-R2 объединяет LightGBM и XGBoost. ML-R3 — отдельная модель (32 признака). Полный гибрид с правилами не оценивается здесь.'))
        self.ml_rows=[]
        try:
            m=metadata();self.ml_rows=read_metrics()
            self.ml_note.setText(f"ML-R2 / ML-R3 (ClaMP + Yousuf): обучение {m['split']['train']['n']} • Валидация: {m['split']['validation']['n']} • Тест: {m['split']['test']['n']} • 22 / 32 признака. Пороги выбраны на валидации.")
        except (OSError,ValueError,ModelUnavailable,KeyError):
            self.ml_note.setText('Нет отчёта модели. Восстановите папку models из архива.')
        self.render_ml()
        self.menu.currentRowChanged.connect(self.switch)
        self.menu.setCurrentRow(4)

    def hash_summary(self):
        meta=self.signatures.info()
        stamp=meta.get('updated','ещё не обновлялась')
        self.hashinfo.setText(f'Импортировано: {len(self.signatures.values())}  •  Учебная база: 1\nПоследняя запись: {stamp}  •  {meta.get("source","Нет источника")}')
    def update_hashes(self):
        url=self.feed_url.text().strip()
        if not url.startswith('https://'):
            return QMessageBox.warning(self,'Обновление','Укажите утверждённый HTTPS-источник текстовых SHA-256.')
        if QMessageBox.question(self,'Обновление','Источник утверждён и не содержит файлов? Успешная загрузка заменит список. Продолжить?')!=QMessageBox.StandardButton.Yes:return
        self.busy();self.feed_result.setText('Проверка источника…')
        self.trial=FeedTrial(url)
        self.trial.ready.connect(self.apply_feed)
        self.trial.finished.connect(self.unlock)
        self.trial.start()
    def apply_feed(self,values,error):
        if error:
            self.feed_result.setText(error);return
        try:self.signatures.replace(values,'Утверждённый HTTPS-источник');self.hash_summary();self.feed_result.setText('Список обновлён.')
        except (sqlite3.Error,ValueError):self.feed_result.setText('Сохранить список не удалось; старая база не заменена.')
    def filtered_history(self):
        text=self.history_search.text().casefold().strip()
        status=self.history_status.currentText()
        return [r for r in self.db.recent() if (status=='Все статусы' or r[3]==status) and (not text or text in (' '.join(map(str,r[1:]))).casefold())]
    def refresh_history(self,*args):
        fill(self.history,self.filtered_history())
    def start_ml(self):
        self.busy();self.ml_note.setText('Повторная оценка сохранённой отложенной выборки…')
        self.trial=Trial(run_holdout)
        self.trial.ready.connect(self.display_ml)
        self.trial.finished.connect(self.unlock)
        self.trial.start()
    def display_ml(self,rows):
        if not rows:self.ml_note.setText('Не удалось выполнить оценку. Проверьте модели и зависимости.');return
        self.ml_rows=rows
        try:self.ml_plot.curves=saved_curves()
        except (OSError,ValueError):self.ml_plot.curves={}
        self.ml_plot.update()
        self.ml_note.setText('ML-R2 и ML-R3: повторно оценена общая отложенная выборка ClaMP + Yousuf. Время и RSS — текущая среда.')
        self.render_ml()
    def start_external(self):
        path=QFileDialog.getOpenFileName(self,'Выберите CSV числовых признаков','','CSV (*.csv)')[0]
        if not path:return
        self.evaluate_external(path)
    def start_final(self):
        self.evaluate_external(str(Path(__file__).resolve().parent/'data'/'ML_R3_final_176.csv'))
    def evaluate_external(self,path):
        self.busy()
        self.ml_note.setText('Внешняя оценка: проверка разметки, схемы и пересечений…')
        def work():
            try:
                result=run_external(path)
                try:result['folder']=str(save_protocol(result))
                except OSError:result['folder']=''
                return result
            except ValueError as exc:
                return {'error':str(exc)}
            except Exception:
                return {'error':'Не удалось выполнить оценку. Проверьте набор и зависимости.'}
        self.trial=Trial(work)
        self.trial.ready.connect(self.display_external)
        self.trial.finished.connect(self.unlock)
        self.trial.start()

    def display_external(self,result):
        if not result or 'error' in result:
            self.ml_note.setText('Внешняя оценка не завершена. В таблице — прежний результат.')
            QMessageBox.warning(self,'Внешний CSV',result.get('error','Ошибка оценки.') if result else 'Ошибка оценки.')
            return
        self.ml_rows=result['rows']
        self.ml_plot.curves=result['curves'];self.ml_plot.update()
        s=result['stats']
        self.ml_note.setText(f"Внешний набор: {s['evaluated']} записей (0: {s['benign']}, 1: {s['malicious']}). "
                             f"Исключено: формат {s['unsupported']}, ошибки {s['invalid']}, "
                             f"конфликты {s['conflicting']}, дубликаты {s['duplicates']}, пересечения {s['overlap']}. "+
                             ("ML-R2 и ML-R3. " if s.get('hgb_available') else "Только ML-R2 (нет 32 допустимых признаков). ")+
                             ("Новые семейства Moreira; исходный отбор 518→176 — в протоколе исследования." if s.get('dataset')=='ML_R3_final_176.csv' else "Независимость источника требует подтверждения."))
        self.render_ml()
        if result.get('folder'):
            QMessageBox.information(self,'Внешний CSV','Метрики и протокол сохранены в:\n'+result['folder'])
        else:
            QMessageBox.warning(self,'Внешний CSV','Оценка выполнена, но протокол не удалось записать. Сохраните CSV из окна.')
    def render_ml(self,*args):
        indices=[(0,5,6,7,8,9,10,11),(0,1,2,3,4,12),(0,13,14,15)][self.ml_view.currentIndex()]
        self.ml_table.setColumnCount(len(indices));self.ml_table.setHorizontalHeaderLabels([ML_HEADERS[i] for i in indices])
        fill(self.ml_table,[[row[i] for i in indices] for row in self.ml_rows])
    def import_hashes(self):
        path=QFileDialog.getOpenFileName(self,'Текстовый список SHA-256','','TXT (*.txt);;Все файлы (*)')[0]
        if not path: return
        try:
            values=parse(path)
            if QMessageBox.question(self,'Импорт',f'Заменить импортированный список? Новых записей: {len(values)}') != QMessageBox.StandardButton.Yes:
                return
            self.signatures.replace(values)
            self.hash_summary()
        except ValueError as exc:
            QMessageBox.warning(self,'Импорт',str(exc))
        except (OSError,sqlite3.Error):
            QMessageBox.warning(self,'Импорт','Не удалось прочитать или сохранить список.')
    def clear_hashes(self):
        if QMessageBox.question(self,'Импорт','Удалить импортированные SHA-256? Учебный маркер останется.')==QMessageBox.StandardButton.Yes:
            try: self.signatures.replace(set());self.hash_summary()
            except sqlite3.Error: QMessageBox.warning(self,'Импорт','Не удалось очистить список.')
    def safe_test(self):
        paths=QFileDialog.getOpenFileNames(self,'Выберите только известные безопасные файлы','','Все файлы (*)')[0]
        if not paths: return
        if len(paths)>200:
            return QMessageBox.warning(self,'Испытание','Выберите не более 200 файлов.')
        hashes=self.signatures.values();limit=int(self.limit.currentText())
        self.run_extra(SAFE_HEADERS,lambda:benign(paths,hashes,limit))
    def function_test(self):
        self.run_extra(FUNCTION_HEADERS,functional)
    def perf_test(self):
        self.run_extra(PERF_HEADERS,performance)
    def run_extra(self,headers,func):
        self.extra_headers=headers
        self.extra_rows=[]
        self.extra_table.setRowCount(0);self.graph.update_data([])
        self.extra_note.setText('Выполняется…')
        self.busy()
        self.trial=Trial(func)
        self.trial.ready.connect(self.display_extra)
        self.trial.finished.connect(self.unlock)
        self.trial.start()
    def display_extra(self,rows):
        self.extra_rows=rows
        self.extra_table.setColumnCount(len(self.extra_headers))
        self.extra_table.setHorizontalHeaderLabels(self.extra_headers)
        fill(self.extra_table,rows)
        perf=self.extra_headers==PERF_HEADERS
        self.volume.setVisible(perf)
        if not rows:
            self.extra_note.setText('Испытание не завершено. Проверьте доступность файлов.')
        elif self.extra_headers==FUNCTION_HEADERS:
            passed=sum(r[4]=='Пройден' for r in rows)
            self.extra_note.setText(f'Пройдено: {passed} из {len(rows)} • Временные учебные образцы; личный журнал не изменён.')
        elif perf:
            self.extra_note.setText('График: медианное время (мс) одного обхода. Только встроенная база.')
        else:
            self.extra_note.setText('График: доля ложных сигналов FPR (%). Истинные метки заданы выбором безопасных файлов.')
        self.extra_chart()
    def extra_chart(self,*args):
        if self.extra_headers==FUNCTION_HEADERS:
            passed=sum(r[4]=='Пройден' for r in self.extra_rows)
            failed=len(self.extra_rows)-passed
            self.graph.update_data([('Пройдено',passed),('Ошибки',failed)],max(len(self.extra_rows),1),'')
        elif self.extra_headers==PERF_HEADERS:
            n=(8,32,128)[self.volume.currentIndex()]
            values=[(r[0],r[3]) for r in self.extra_rows if r[1]==n]
            self.graph.update_data(values,max([v for _,v in values] or [1]),'мс')
        else:
            self.graph.update_data([(r[0],r[6]) for r in self.extra_rows])
    def extra_details(self,i,j):
        if not 0<=i<len(self.extra_rows):return
        QMessageBox.information(self,'Результат',chr(10).join(f'{k}: {v}' for k,v in zip(self.extra_headers,self.extra_rows[i])))
    def busy(self):
        for w in self.actions+[self.mode,self.run_test,self.safe_btn,self.perf_btn,self.function_btn,self.import_btn,self.reset_hash,self.update_btn,self.ml_run,self.external_run,self.final_run]:
            w.setEnabled(False)

    def persist(self,*args):
        try:
            with self.db.db:
                self.db.db.executemany('INSERT OR REPLACE INTO prefs VALUES (?,?)',
                    [('demo',int(self.demo.isChecked())),('signed',int(self.signed.isChecked())),
                     ('limit',int(self.limit.currentText()))])
        except sqlite3.Error:
            QMessageBox.warning(self,'Настройки','Параметры не сохранены.')

    def card(self,i,j):
        if not 0<=i<len(self.results):return
        values = dict(zip(HEAD,self.results[i]))
        values.update(self.cards.get(i,{}))
        QMessageBox.information(self,'Карточка проверки',chr(10).join(f'{k}   {v}' for k,v in values.items()))

    def dashboard(self):
        rows = self.db.recent()
        counts = [(name,sum(r[3]==name for r in rows)) for name in ('Высокий','Средний','Контроль','Без сигналов','Пропуск')]
        for label_widget,value in zip(self.metric_values,(len(rows),counts[0][1]+counts[1][1],counts[2][1],counts[3][1],counts[4][1])):
            label_widget.setText(str(value))
        fill(self.overview,[(n,v,round(100*v/len(rows),1) if rows else '—') for n,v in counts])


    def page(self, title, note):
        widget = QWidget()
        self.pages.addWidget(widget)
        box = QVBoxLayout(widget)
        box.setContentsMargins(22,20,22,18)
        box.setSpacing(14)
        box.addWidget(label(title,'title'))
        box.addWidget(label(note))
        return box

    def switch(self, index):
        self.pages.setCurrentIndex(index)
        self.timer.stop()
        self.history.setColumnHidden(0,self.demo.isChecked())
        for col in (0,1):
            self.proc.setColumnHidden(col,self.demo.isChecked())
        if index==4:
            self.dashboard()
        if index == 1:
            self.refresh()
            self.timer.start(3000)
        if index == 2:
            self.refresh_history()

    def refresh(self):
        import psutil
        rows = snapshot()
        self.load.setText(f'Доступно процессов: {len(rows)}     •     ОЗУ системы: {psutil.virtual_memory().percent}%')
        fill(self.proc,rows)

    def export_buttons(self,page,headers,source):
        bar = QHBoxLayout()
        page.addLayout(bar)
        bar.addStretch()
        for ext in ('CSV','PDF'):
            button(bar,'Сохранить '+ext,lambda e=ext:self.export(e,headers,source()))
        return bar

    def export(self,ext,headers,rows):
        if not rows:
            return QMessageBox.information(self,'Отчёт','Пока нет данных.')
        suffix = '.'+ext.lower()
        path = QFileDialog.getSaveFileName(self,'Новый отчёт','CyberGuard'+suffix,ext+' (*'+suffix+')')[0]
        if not path:
            return
        if not path.lower().endswith(suffix):
            path += suffix
        try:
            (save_csv if ext=='CSV' else save_pdf)(path,headers,rows)
        except FileExistsError:
            QMessageBox.warning(self,'Отчёт','Выберите новое имя. Замена файлов отключена.')
        except Exception:
            QMessageBox.warning(self,'Отчёт','Записать отчёт не удалось. Проверьте права на папку.')
        else:
            QMessageBox.information(self,'Отчёт','Отчёт сохранён.')

    def start(self,folder):
        path = QFileDialog.getExistingDirectory(self,'Выберите локальную папку') if folder else QFileDialog.getOpenFileName(self,'Выберите файл')[0]
        if not path:
            return
        self.busy()
        self.cancel.setEnabled(True)
        self.run_test.setEnabled(False)
        self.results = []
        fill(self.files,[])
        self.info.setText('Проверка выполняется…')
        self.job = Worker(path,self.mode.currentIndex())
        self.job.verify = self.signed.isChecked()
        self.job.limit = int(self.limit.currentText())
        self.job.imported = self.signatures.values()
        self.cards = self.job.cards
        self.job.ready.connect(self.done)
        self.job.progress.connect(self.show_progress)
        self.scan_progress.setRange(0,0);self.scan_progress.show()
        self.job.finished.connect(self.unlock)
        self.job.start()

    def show_progress(self,checked,skipped,queued):
        self.info.setText(f'Проверено: {checked}  •  Пропущено: {skipped}  •  В очереди: {queued}')

    def abort(self):
        self.job.stop.set()
        self.info.setText('Завершение текущего файла…')

    def unlock(self):
        self.run_test.setEnabled(True)
        self.cancel.setEnabled(False)
        for w in self.actions+[self.mode,self.run_test,self.safe_btn,self.perf_btn,self.function_btn,self.import_btn,self.reset_hash,self.update_btn,self.ml_run,self.external_run,self.final_run]:
            w.setEnabled(True)

    def done(self,rows,message):
        self.scan_progress.hide()
        self.results = rows
        fill(self.files,rows)
        skipped = sum(r[2]=='Пропуск' for r in rows)
        alerts = sum(r[2] in ('Высокий','Средний','Контроль') for r in rows)
        self.info.setText(f'{message}   •   Проверено: {len(rows)-skipped}   •   Сигналов: {alerts}   •   Пропусков: {skipped}')
        try:
            self.db.save(rows)
            self.dashboard()
            if self.menu.currentRow()==2:
                self.refresh_history()
        except sqlite3.Error:
            QMessageBox.warning(self,'Журнал','Не удалось записать результаты.')

    def clear(self):
        if QMessageBox.question(self,'Журнал','Удалить все записи журнала?') == QMessageBox.StandardButton.Yes:
            self.db.clear()
            self.refresh_history()
            self.dashboard()

    def test(self):
        self.run_test.setEnabled(False)
        self.run_test.setText('Выполняется сравнение…')
        self.busy()
        self.trial = Trial()
        self.trial.ready.connect(self.display_test)
        self.trial.finished.connect(self.unlock)
        self.trial.start()

    def display_test(self,rows):
        self.run_test.setText('Запустить 9 повторов')
        if not rows:
            return QMessageBox.warning(self,'Опыт','Ошибка проверки контрольного набора.')
        self.testrows = rows
        fill(self.tests,[[r[j] for j in (0,5,6,7,8,9)] for r in self.testrows])
        fill(self.counts,[[r[j] for j in (0,1,2,3,4,10,11)] for r in self.testrows])
        self.update_metric()

    def update_metric(self,*args):
        for (meter,value),row in zip(self.bars,self.testrows):
            v=row[5+self.metric_choice.currentIndex()]
            meter.setValue(round(v*100) if isinstance(v,(int,float)) else 0)
            value.setText(f'{v}%')

    def closeEvent(self,event):
        if self.trial and self.trial.isRunning():
            event.ignore()
            self.run_test.setText('Дождитесь окончания опыта перед закрытием')
            return
        if self.job and self.job.isRunning():
            self.abort()
            event.ignore()
        else:
            self.db.db.close()
            event.accept()

if __name__ == '__main__':
    app = QApplication(sys.argv)
    app.setStyle('Fusion')
    app.setStyleSheet(STYLE)
    try:
        window = Window()
    except sqlite3.Error:
        QMessageBox.warning(None,'CyberGuard','Распакуйте проект в доступную для записи папку.')
        sys.exit(1)
    window.show()
    sys.exit(app.exec())
