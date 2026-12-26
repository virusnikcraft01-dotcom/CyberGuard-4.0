"""One-click reproducible local tests. No changes to the user's database."""
import os
os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
from datetime import datetime
import json
import platform
from pathlib import Path
import sys
import psutil
from PySide6 import __version__ as qt_version
from PySide6.QtWidgets import QApplication
from research import experiment, HEADERS
from evaluation import performance, PERF_HEADERS
from functional import functional, FUNCTION_HEADERS
from reports import save_csv, save_pdf
from ml_report import run_holdout,HEADERS as ML_HEADERS
from ml_runtime import metadata as model_metadata
from external_ml import run_external
from hgb_runtime import EXPECTED as HGB_HASH
import shutil

def main():
    app = QApplication([])
    folder = Path(__file__).resolve().parent/'results'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    folder.mkdir(parents=True)
    metadata = dict(
        os=platform.platform(), processor=platform.processor() or 'not reported',
        logical_cpus=psutil.cpu_count(), ram_gib=round(psutil.virtual_memory().total/2**30,2),
        python=platform.python_version(), pyside6=qt_version, psutil=psutil.__version__,
        local_time=datetime.now().isoformat(timespec='seconds'),
        description='Safe synthetic rule tests and numeric PE header holdout; no real malware binaries. Timings relate to this computer.'
    )
    model=model_metadata()
    metadata['model_revision']=model.get('model_revision','ML-R1')
    metadata['model_files']={**model['files'],'hgb32.json':HGB_HASH}
    metadata['candidate_revision']='ML-R3'
    metadata['holdout_split']=model['split']['test']
    comparison=Path(__file__).resolve().parent/'models'/'comparison_r1_r2.csv'
    if comparison.exists():shutil.copyfile(comparison,folder/comparison.name)
    (folder/'environment.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2),encoding='utf-8')
    cases = [('functional',FUNCTION_HEADERS,functional),('comparison',HEADERS,experiment),
             ('performance',PERF_HEADERS,performance),('ml_holdout',ML_HEADERS,run_holdout)]
    all_passed=True
    for name,headers,func in cases:
        print('Running:',name,flush=True)
        rows=func()
        save_csv(str(folder/(name+'.csv')),headers,rows)
        save_pdf(str(folder/(name+'.pdf')),headers,rows)
        if name=='functional':
            passed=sum(r[-1]=='Пройден' for r in rows)
            print(f'Functional: {passed}/{len(rows)}',flush=True)
            all_passed=passed==len(rows)
    print('Running: ml_final_176',flush=True)
    r=run_external(Path(__file__).resolve().parent/'data'/'ML_R3_final_176.csv')
    save_csv(str(folder/'ml_final_176.csv'),ML_HEADERS,r['rows'])
    save_pdf(str(folder/'ml_final_176.pdf'),ML_HEADERS,r['rows'])
    (folder/'ml_final_176_protocol.json').write_text(json.dumps({k:v for k,v in r.items() if k!='rows'},ensure_ascii=False,indent=2),encoding='utf-8')
    print('Reports:',folder,flush=True)
    print('Results concern the test scenarios only. Independently selected benign files must be tested separately in the GUI.')
    return 0 if all_passed else 1

if __name__=='__main__':
    sys.exit(main())
