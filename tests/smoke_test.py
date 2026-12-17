"""Synthetic-only test of core training, chronological construction and export."""
import sys,tempfile
from pathlib import Path
from types import SimpleNamespace
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'fashion_model_training'))
import numpy as np,pandas as pd,torch
from forecast_pipeline import build
from final_model import evaluate_fold

torch.set_num_threads(1)
rng=np.random.default_rng(42); features=['coat_share','dress_share','denim_share']; rows=[]
for b in ['a','b','c','d']:
 for s in ['spring','fall']:
  for year in range(2000,2024):
   rows.append(dict(brand_key=b,season=s,year=year,n_tagged=20,description='sample',publish_date=f'{year-1}-10-01',**dict(zip(features,rng.uniform(.05,.8,3)))))
C=pd.DataFrame(rows); args=SimpleNamespace(features=features,with_text=False,with_visual=False,seeds=[42],epochs=2,device='cpu')
for t,future in [(2023,False),(2025,True)]:
 parts=[build(C,features,range(2005,t-3),3,10),build(C,features,[t-2],3,10),build(C,features,[t],3,10,future=future)]
 assert all(p is not None for p in parts)
 assert all((p['meta'].history_end<=p['meta'].target_year-2).all() for p in parts)
 with tempfile.TemporaryDirectory() as tmp:
  m,p=evaluate_fold(parts,args,Path(tmp),future)
  assert len(m) and len(p) and (Path(tmp)/'selection.json').exists()
  assert p[[c for c in p if c.startswith('pred_')]].notna().all().all()
  assert not m[m.split.eq('validation') & m.selected].empty
  assert ('forecast' in p.split.values)==future
  assert (Path(tmp)/'residual_transformer_42_history.csv').exists()
print('PASS: numerical training, validation selection, retrospective test and forecast exports (synthetic only)')
