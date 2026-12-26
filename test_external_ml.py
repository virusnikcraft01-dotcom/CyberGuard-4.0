"""Verification with synthetic numerical rows; not an independent experiment."""
from pathlib import Path
from tempfile import TemporaryDirectory
import pandas as pd
from external_ml import prepare_external, run_external, NEEDED
from ml_report import run_holdout

def test():
    ref=Path(__file__).resolve().parent/'data'/'ClaMP_Raw-5184.csv'
    df=pd.read_csv(ref)
    base=df[(df.Machine==332)&(df.Magic==267)&
            (df.NumberOfSections>=1)&(df.NumberOfSections<=96)&
            (df.SizeOfOptionalHeader>=96)].iloc[0][NEEDED].copy()
    try:
        prepare_external(ref)
        raise AssertionError('Overlap check missed source')
    except ValueError as ex:
        assert 'Нет новых' in str(ex)
    other=ref.with_name('PE_Header_CyberGuard.csv')
    try:
        prepare_external(other)
        raise AssertionError('Second source mistakenly accepted as independent')
    except ValueError as ex:
        assert 'Нет новых' in str(ex)
    with TemporaryDirectory() as d:
        rows=[]
        for j,cls in enumerate([0,1,1,0,1,0]):
            r=base.copy();r['SizeOfCode']=123456789+j*32;r['class']=cls;rows.append(r)
        rows.append(rows[0].copy())
        bad=rows[1].copy();bad['Machine']=34404;rows.append(bad)
        bad=rows[2].copy();bad['class']=7;rows.append(bad)
        clash=rows[3].copy();clash['class']=1;rows.append(clash)
        rows.append(base.copy())
        path=Path(d)/'test_only.csv'
        pd.DataFrame(rows)[NEEDED].to_csv(path,index=False)
        _,_,s=prepare_external(path)
        assert [s[k] for k in ('duplicates','unsupported','invalid','conflicting','overlap','evaluated')]==[1,1,1,2,1,5]
        result=run_external(path)
        assert len(result['rows'])==3 and all(sum(r[1:5])==5 for r in result['rows'])
        assert set(result['curves'])=={'LightGBM','XGBoost','Ансамбль ML'}
    h=run_holdout()
    assert [r[8] for r in h]==[95.93,95.74,95.88,96.83]
    final=run_external(ref.with_name('ML_R3_final_176.csv'))
    assert final['stats']['evaluated']==176 and [r[8] for r in final['rows']]==[79.17,81.15,80.5,81.51]
    print('PASS: overlap rejection, filtering, 3/4 models, curves, unchanged holdout, final cohort.')
    print('Synthetic test only, not a result of independent malware detection.')
if __name__=='__main__':
    test()
