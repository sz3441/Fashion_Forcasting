import sys,tempfile,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import app as module
from fastapi.testclient import TestClient
import pandas as pd
with tempfile.TemporaryDirectory() as tmp:
    module.ROOT=Path(tmp); base=module.ROOT/'results'/'final'; base.mkdir(parents=True)
    c=TestClient(module.app)
    assert c.get('/health').json()['runs']==[]
    assert c.get('/metrics').status_code==404
    (base/'manifest.json').write_text(json.dumps({'observed_latest_year':2023}))
    pd.DataFrame([dict(target_year=2025,season='spring',brand_key='fixture',model='historical_mean',selected=True,split='forecast',pred_dress_share=.3,baseline_dress_share=.2)]).to_csv(base/'predictions.csv',index=False)
    pd.DataFrame([dict(target_year=2025,model='historical_mean',split='validation',mae=.04)]).to_csv(base/'metrics.csv',index=False)
    assert c.get('/health').json()['runs']==['final']
    assert c.get('/models').status_code==200
    assert c.get('/metrics').status_code==200
    r=c.post('/predict',json={'year':2025,'season':'spring'}); assert r.status_code==200,r.text
    assert r.json()['rows'][0]['predicted_pct']==30
    assert c.get('/forecast/2025/spring').status_code==200
    assert c.get('/forecast/2027/spring').status_code==404
    assert c.get('/download/metrics.csv').status_code==200
    assert c.get('/training-curve',params={'file':'../../app.py'}).status_code==404
    assert c.get('/docs').status_code==200
print('API fixture tests passed')
