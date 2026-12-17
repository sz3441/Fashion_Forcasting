"""Rolling-origin evaluation and future forecasts using residual learning and optional modalities."""
import argparse,json,copy
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader,TensorDataset
from sklearn.decomposition import PCA
from train import metrics
from train_advanced import ResidualModel

KEY=['brand_key','season']
def build(C,features,targets,lookback,min_tagged,visual=None,future=False):
    xs=[]; ys=[]; meta=[]; docs=[]; vs=[]
    vd={} if visual is None else {(r.brand_key,r.season,int(r.year)):r for r in visual.itertuples()}
    for (b,s),g in C.groupby(KEY):
        g=g.set_index('year').sort_index(); valid=g[g.n_tagged>=min_tagged]
        for t in targets:
            years=list(range(t-lookback-1,t-1)); cutoff=pd.Timestamp(f'{t-1}-01-01',tz='UTC')
            if not all(y in valid.index for y in years) or (not future and t not in valid.index): continue
            h=valid.loc[years]; x=h[features].to_numpy(np.float32)
            if not np.isfinite(x).all(): continue
            xs.append(x); ys.append(np.full(len(features),np.nan) if future else valid.loc[t,features].to_numpy(np.float32))
            meta.append(dict(brand_key=b,season=s,target_year=t,history_start=years[0],history_end=years[-1]))
            dates=pd.to_datetime(h.publish_date,utc=True,errors='coerce'); docs.append(' '.join(h.loc[(dates<cutoff)&h.description.notna(),'description'].astype(str)))
            vv=[]
            for y in years:
                r=vd.get((b,s,y))
                if r is not None and pd.notna(r.publish_date) and pd.to_datetime(r.publish_date,utc=True)<cutoff: vv.append(np.asarray(r.embedding,dtype=np.float32))
            vs.append(np.mean(vv,axis=0) if vv else None)
    if not xs: return None
    return dict(x=np.stack(xs),y=np.stack(ys).astype(np.float32),meta=pd.DataFrame(meta),docs=docs,visual=vs)

def encode_docs(parts):
    from sentence_transformers import SentenceTransformer
    model=SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2',device='cpu')
    unique=list(dict.fromkeys(d for p in parts for d in p['docs'] if d.strip())); lookup={}
    if unique:
        chunks=[]; owners=[]
        for i,d in enumerate(unique):
            ids=model.tokenizer.encode(d,add_special_tokens=False)
            for j in range(0,len(ids),220): chunks.append(model.tokenizer.decode(ids[j:j+220])); owners.append(i)
        em=model.encode(chunks,batch_size=32,normalize_embeddings=True,show_progress_bar=True); sums=np.zeros((len(unique),em.shape[1]),np.float32); counts=np.bincount(owners,minlength=len(unique)); np.add.at(sums,owners,em); lookup=dict(zip(unique,sums/counts[:,None]))
    for p in parts: p['text']=[lookup.get(d) for d in p['docs']]

def compact(parts,key):
    tr=[x for x in parts[0][key] if x is not None]
    if len(tr)<2: raise ValueError(f'Not enough training {key} features in fold')
    tr=np.stack(tr); pca=PCA(n_components=min(32,len(tr)-1,tr.shape[1]),random_state=42).fit(tr)
    result=[]
    for p in parts:
        present=np.array([x is not None for x in p[key]]); z=np.zeros((len(present),pca.n_components_),np.float32)
        if present.any(): z[present]=pca.transform(np.stack([x for x in p[key] if x is not None]))
        result.append(np.column_stack((z,present)).astype(np.float32))
    return result,pca

def fit(parts,aux,epochs,seed,device,history_path=None):
    torch.manual_seed(seed); tr,va,ev=parts; model=ResidualModel(tr['x'].shape[-1],tr['x'].shape[1],aux[0].shape[1]).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.001)
    loader=DataLoader(TensorDataset(*(torch.from_numpy(z) for z in (tr['x'],tr['y'],aux[0]))),batch_size=64,shuffle=True,generator=torch.Generator().manual_seed(seed))
    def predict(i):
        model.eval(); out=[]
        with torch.no_grad():
            for j in range(0,len(parts[i]['x']),128):
                sl=slice(j,j+128); out.append(model(torch.from_numpy(parts[i]['x'][sl]).to(device),torch.from_numpy(aux[i][sl]).to(device)).clamp(0,1).cpu().numpy())
        return np.concatenate(out)
    best=np.abs(predict(1)-va['y']).mean(); state=copy.deepcopy(model.state_dict()); wait=0; history=[dict(epoch=0,validation_mae=float(best),train_mae=None)]
    for epoch in range(epochs):
        model.train(); total=0.
        for x,y,z in loader:
            x,y,z=x.to(device),y.to(device),z.to(device); opt.zero_grad(); loss=nn.functional.l1_loss(model(x,z),y); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(),1.); opt.step(); total+=loss.item()*len(x)
        score=np.abs(predict(1)-va['y']).mean()
        history.append(dict(epoch=epoch+1,validation_mae=float(score),train_mae=total/len(tr['x'])))
        if score<best-1e-7: best=score; state=copy.deepcopy(model.state_dict()); wait=0
        else:
            wait+=1
            if wait>=12: break
    model.load_state_dict(state)
    if history_path is not None: pd.DataFrame(history).to_csv(history_path,index=False)
    return predict(1),predict(2),{k:v.cpu() for k,v in state.items()}

def main():
    p=argparse.ArgumentParser(); p.add_argument('--data-dir',type=Path,default=Path(__file__).resolve().parents[1]/'data'/'processed'); p.add_argument('--output-dir',type=Path,default=Path('results_full')); p.add_argument('--years',type=int,nargs='+',default=[2019,2020,2021,2022,2023]); p.add_argument('--future-year',type=int); p.add_argument('--lookback',type=int,default=3); p.add_argument('--min-tagged',type=int,default=10); p.add_argument('--epochs',type=int,default=60); p.add_argument('--seeds',type=int,nargs='+',default=[42,43,44]); p.add_argument('--with-text',action='store_true'); p.add_argument('--with-visual',action='store_true'); p.add_argument('--device',default='auto',choices=['auto','cpu','mps','cuda']); a=p.parse_args()
    if min(a.lookback,a.min_tagged,a.epochs)<1: p.error('Positive arguments required')
    device=a.device if a.device!='auto' else ('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'); print('Device',device)
    out=a.output_dir; out.mkdir(parents=True,exist_ok=True)
    C=pd.read_parquet(a.data_dir/'collection_features.parquet'); C=C[C.category.eq('ready-to-wear')].copy(); features=[c for c in C if c.endswith('_share')]; assert features and not C.duplicated(KEY+['year']).any()
    V=pd.read_parquet(a.data_dir/'visual_features.parquet') if a.with_visual else None
    if V is not None: assert not V.duplicated(KEY+['year']).any()
    observed=sorted(C.year.unique()); print('Observed years',observed[0],observed[-1]); years=[a.future_year] if a.future_year is not None else a.years
    if a.future_year is not None and a.future_year<=max(observed): raise ValueError('Future year must exceed latest observed year; use --years for backtests.')
    rows=[]; forecasts=[]
    for t in years:
        # two-year availability gap between train, validation and evaluation targets
        valyear=t-2; trainyears=[int(y) for y in observed if y<=valyear-2]
        parts=[build(C,features,trainyears,a.lookback,a.min_tagged,V),build(C,features,[valyear],a.lookback,a.min_tagged,V),build(C,features,[t],a.lookback,a.min_tagged,V,future=a.future_year is not None)]
        if any(x is None for x in parts): raise ValueError(f'No eligible sequences for target {t}, validation {valyear}, or train. Latest observed year {max(observed)}; do not fabricate missing histories.')
        print('Target',t,'validation',valyear,'samples',[len(z['x']) for z in parts],flush=True)
        modes={'residual_numeric': [np.zeros((len(z['x']),0),np.float32) for z in parts]}; preprocess={}
        if a.with_text:
            encode_docs(parts); modes['residual_text'],preprocess['text']=compact(parts,'text')
        if a.with_visual:
            modes['residual_visual'],preprocess['visual']=compact(parts,'visual')
        if a.with_text and a.with_visual: modes['residual_both']=[np.concatenate([x,y],axis=1) for x,y in zip(modes['residual_text'],modes['residual_visual'])]
        preds={'historical_mean':(parts[1]['x'].mean(1),parts[2]['x'].mean(1)), 'persistence':(parts[1]['x'][:,-1],parts[2]['x'][:,-1])}
        import joblib
        fold=out/f'fold_{t}'; fold.mkdir(exist_ok=True); joblib.dump(preprocess,fold/'pca.joblib')
        for name,aux in modes.items():
            runs=[]
            for seed in a.seeds:
                v,e,state=fit(parts,aux,a.epochs,seed,device); runs.append((v,e)); torch.save(dict(state_dict=state,features=features,lookback=a.lookback,aux_dim=aux[0].shape[1]),fold/f'{name}_{seed}.pt')
            preds[name]=tuple(np.mean([r[i] for r in runs],axis=0) for i in (0,1))
        scores={n:metrics(parts[1]['y'],v)['mae'] for n,(v,e) in preds.items()}; winner=min(scores,key=scores.get); print('Selected',winner,scores,flush=True)
        for name,(v,e) in preds.items():
            rows.append(dict(target_year=t,model=name,split='validation',selected=name==winner,**metrics(parts[1]['y'],v)))
            if a.future_year is None: rows.append(dict(target_year=t,model=name,split='backtest',selected=name==winner,**metrics(parts[2]['y'],e)))
        pred=preds[winner][1]; m=parts[2]['meta'].copy(); m['model']=winner
        for j,f in enumerate(features):
            m['pred_'+f]=pred[:,j]; m['baseline_'+f]=parts[2]['x'].mean(1)[:,j]
            if a.future_year is None: m['actual_'+f]=parts[2]['y'][:,j]
        forecasts.append(m)
    pd.DataFrame(rows).to_csv(out/'metrics.csv',index=False); pd.concat(forecasts,ignore_index=True).to_csv(out/'predictions.csv',index=False)
    (out/'config.json').write_text(json.dumps(vars(a),default=str,indent=2)); print('Saved',out)
if __name__=='__main__': main()
