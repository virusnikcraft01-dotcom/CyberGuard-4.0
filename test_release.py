"""Run with the project's Python. Does not use any real malware."""
import os
os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
from main import *
from pathlib import Path
from tempfile import TemporaryDirectory
import database
from scanner import inspect
app=QApplication([])
app.setStyle('Fusion');app.setStyleSheet(STYLE)
with TemporaryDirectory() as tmp:
    folder=Path(tmp)
    database.__file__=str(folder/'database.py')
    j=Journal();j.save([('Объект 0001','Комбинированный','Без сигналов','Правила не сработали')]);j.db.close()
    w=Window();w.show()
    assert len(w.db.recent())==1
    hashes=parse('demo_hashes.txt')
    w.signatures.replace(hashes)
    assert w.signatures.values()==hashes
    assert inspect(Path('examples/normal.txt'),2,imported=hashes)[0]=='Высокий'
    assert inspect(Path('examples/normal.txt'),1,imported=hashes)[0]=='Без сигналов'
    bad=folder/'invalid.txt';bad.write_text('broken')
    try: parse(bad)
    except ValueError: pass
    else: raise AssertionError('invalid hash accepted')
    assert w.signatures.values()==hashes
    good=folder/'private_name.txt';good.write_text('Independent safe test')
    missing=folder/'absent.txt'
    assert benign([good,missing],hashes,64)[0][2:7]==(1,0,1,1,0.0)
    w.done(*scan('examples',2,threading.Event(),imported=hashes))
    assert len(w.results)==3
    w.test();w.trial.wait();app.processEvents()
    assert len(w.testrows)==3 and w.testrows[2][1]==48
    w.menu.setCurrentRow(3)
    w.metric_choice.setCurrentIndex(0)
    assert w.bars[2][0].value()==10000
    w.menu.setCurrentRow(6)
    w.run_extra(SAFE_HEADERS,lambda:benign([good],hashes,64));w.trial.wait();app.processEvents()
    assert len(w.extra_rows)==7 and all(r[3]==0 for r in w.extra_rows)
    cases=[(TEST,w.testrows),(SAFE_HEADERS,w.extra_rows),(HISTORY,w.db.recent())]
    w.perf_test();w.trial.wait();app.processEvents()
    assert len(w.extra_rows)==9
    cases.append((PERF_HEADERS,w.extra_rows))
    w.volume.setCurrentIndex(2);app.processEvents()
    print(w.extra_rows)
    w.function_test();w.trial.wait();app.processEvents()
    assert len(w.extra_rows)==26 and all(r[4]=='Пройден' for r in w.extra_rows)
    cases.append((FUNCTION_HEADERS,w.extra_rows))
    w.menu.setCurrentRow(2)
    w.history_search.setText('не существует');assert w.history.rowCount()==0
    w.history_search.clear();assert w.history.rowCount()==4
    w.menu.setCurrentRow(7);app.processEvents()
    w.start_ml();w.trial.wait();app.processEvents()
    assert len(w.ml_rows)==4 and round(w.ml_rows[2][8],2)==95.88
    cases.append((ML_HEADERS,w.ml_rows))
    w.curve_choice.setCurrentIndex(1);app.processEvents()
    for i,(headers,rows) in enumerate(cases):
        csvpath=folder/f'{i}.csv';pdfpath=folder/f'{i}.pdf'
        save_csv(str(csvpath),headers,rows);save_pdf(str(pdfpath),headers,rows)
        assert 'private_name' not in csvpath.read_text(encoding='utf-8-sig')
        assert pdfpath.stat().st_size>1000
        assert pdfpath.read_bytes().startswith(b'%PDF-')
    w.menu.setCurrentRow(5);app.processEvents()
    w.signed.setChecked(True);w.close()
    w=Window()
    assert w.signed.isChecked() and w.signatures.values()==hashes and len(w.db.recent())==4
    w.close()
print('PASS: hash import, validation, scanning, journal, settings, metrics, charts, performance, 26 functional checks & ML holdout and reports')
