"""Validate public examples and private historical context case without changing model."""
from pathlib import Path
import pandas as pd
from inference import load_model,predict
from app_utils import EXAMPLES
ROOT=Path(__file__).resolve().parents[1]
def main():
    model,_=load_model(); rows=[]
    def run(name,p,r,expected,source):
        z=predict(model,p,r)
        rows.append(dict(example=name,source=source,intended_label=expected,prediction=z['prediction'],confidence=z['confidence'],matches=z['prediction']==expected,latency_ms=z['latency_ms']))
    for name,(p,r,y) in EXAMPLES.items(): run(name,p,r,y,'selected illustrative')
    test=pd.read_csv(ROOT/'data/test.csv',dtype=str,keep_default_na=False)
    case=test[test.id.eq('rd_0191')]
    if len(case)!=1: raise ValueError('Expected one historical example rd_0191')
    r=case.iloc[0]
    run('Historical sarcasm with context',r.parent_comment,r.reply,'sarcastic','selected historical test')
    run('Historical sarcasm without context','',r.reply,'sarcastic','context ablation; original label retained')
    for invalid in ['', '   ', '!!!']:
        try: predict(model,'',invalid)
        except ValueError: continue
        raise AssertionError('Invalid reply accepted')
    out=ROOT/'results/final_demonstration'; out.mkdir(parents=True,exist_ok=True)
    df=pd.DataFrame(rows); df.to_csv(out/'validation.csv',index=False); print(df.to_string(index=False)); print('Invalid input checks: 3/3 passed')
if __name__=='__main__': main()
