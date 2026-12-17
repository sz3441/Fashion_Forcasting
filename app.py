"""FastAPI dashboard and exported-model prediction service (no Streamlit)."""
from pathlib import Path
from datetime import date
import json
from functools import lru_cache
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
ROOT=Path(__file__).resolve().parent
app=FastAPI(title='FashionLens',version='2.0',description='Explore validation-selected runway forecasts and retrospective evaluations. Predict retrieves precomputed model outputs, not live inference.')
app.mount('/static',StaticFiles(directory=ROOT/'static'),name='static')
class PredictionRequest(BaseModel):
    year:int
    season:str
    model:str|None=None
    brands:list[str]=[]
    run:str='final'
def folder(run):
    if run not in ('final','quick'): raise HTTPException(400,'run must be final or quick')
    return ROOT/'results'/run
@lru_cache(maxsize=4)
def read_csv(path,stamp): return pd.read_csv(path)
def csv(run,name):
    p=folder(run)/name
    if not p.is_file(): raise HTTPException(404,'No completed results. Run python run_project.py first.')
    return read_csv(p,p.stat().st_mtime_ns)
def records(d): return json.loads(d.to_json(orient='records'))
def manifest(run):
    p=folder(run)/'manifest.json'
    if not p.exists(): raise HTTPException(404,'No completed run. Train first.')
    return json.loads(p.read_text())
@app.get('/',include_in_schema=False)
def home(): return FileResponse(ROOT/'static'/'index.html')
@app.get('/health')
def health(): return {'status':'ok','runs':[r for r in ('final','quick') if all((folder(r)/f).is_file() for f in ('manifest.json','predictions.csv','metrics.csv'))]}
@app.get('/manifest')
def get_manifest(run:str='final'): return manifest(run)
@app.get('/models')
def models(run:str='final'):
    d=csv(run,'predictions.csv'); d=d[d.split.isin(['forecast','test'])]
    return records(d[['target_year','season','model','selected','split']].drop_duplicates())
@app.get('/brands')
def brands(year:int,season:str,run:str='final'):
    d=csv(run,'predictions.csv'); return sorted(d.loc[d.target_year.eq(year)&d.season.eq(season)&d.split.isin(['test','forecast']),'brand_key'].unique().tolist())
@app.get('/metrics')
def metrics(run:str='final'): return records(csv(run,'metrics.csv'))
@app.get('/previous-metrics')
def previous(): return records(pd.read_csv(ROOT/'previous_results.csv'))
@app.get('/history')
def history(run:str='final'):
    base=folder(run); return [str(p.relative_to(base)) for p in sorted(base.glob('fold_*/*_history.csv'))]
@app.get('/training-curve')
def curve(file:str,run:str='final'):
    base=folder(run); allowed={str(p.relative_to(base)):p for p in base.glob('fold_*/*_history.csv')}
    if file not in allowed: raise HTTPException(404,'Unknown history file')
    return records(pd.read_csv(allowed[file]))
@app.get('/historical-trends')
def historical():
    p=ROOT/'data'/'processed'/'seasonal_trends.csv'
    if not p.exists(): raise HTTPException(404,'Historical trends not generated')
    return records(pd.read_csv(p))
def forecast(q):
    d=csv(q.run,'predictions.csv'); d=d[d.target_year.eq(q.year)&d.season.eq(q.season)&d.split.isin(['test','forecast'])]
    if d.empty: raise HTTPException(404,'No eligible forecast for requested year and season')
    winners=d.loc[d.selected.eq(True),'model'].unique(); winner=str(winners[0]) if len(winners) else None
    model=q.model or winner; d=d[d.model.eq(model)]
    if q.brands: d=d[d.brand_key.isin(q.brands)]
    if d.empty: raise HTTPException(404,'No matching model or fashion houses')
    kind=str(d.split.iloc[0]); rows=[]
    for c in d.columns:
        if not c.startswith('pred_'): continue
        f=c[5:]; p=float(d[c].mean()*100); b=float(d['baseline_'+f].mean()*100)
        row={'attribute':f.removesuffix('_share'),'predicted_pct':p,'historical_pct':b,'change_pp':p-b}
        if kind=='test': row['actual_pct']=float(d['actual_'+f].mean()*100)
        rows.append(row)
    rows.sort(key=lambda r:-r['predicted_pct']); rising=sorted(rows,key=lambda r:-r['change_pp'])
    return {'year':q.year,'season':q.season,'model':model,'selected_model':winner,'split':kind,'brands':int(d.brand_key.nunique()),'rows':rows,'concept':f"Runway concept featuring {', '.join(r['attribute'] for r in rows[:3])}; explore changes in {', '.join(r['attribute'] for r in rising[:3])}. Creative interpretation only.",'warning':('Retrospective evaluation; previously examined historical years are not independent confirmation.' if kind=='test' else 'Unobserved in source dataset. '+('Retrospective projection, not a current future forecast.' if q.year<=date.today().year else 'Future estimate conditional on historical coverage.')),'source':'Precomputed trained-model outputs; equal-brand averages, not consumer demand.'}
@app.post('/predict')
def predict(q:PredictionRequest): return forecast(q)
@app.get('/forecast/{year}/{season}')
def get_forecast(year:int,season:str,model:str|None=None,run:str='final',brands:list[str]=Query(default=[])):
    return forecast(PredictionRequest(year=year,season=season,model=model,run=run,brands=brands))
@app.get('/download/{name}')
def download(name:str,run:str='final'):
    if name not in ('metrics.csv','predictions.csv','selected_predictions.csv','trend_rankings.csv'): raise HTTPException(404,'Unknown export')
    p=folder(run)/name
    if not p.exists(): raise HTTPException(404,'Export not generated')
    return FileResponse(p,media_type='text/csv',filename=name)
