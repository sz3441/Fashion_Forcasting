"""Final selection protocol: strict two-year availability gaps; validation only selection.
Run via run_project.py. Previously inspected test years are retrospective, not blind.
"""
import argparse, json, hashlib, copy
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import Ridge
import joblib
from forecast_pipeline import build, encode_docs, compact, fit
from train import metrics

ROOT=Path(__file__).resolve().parents[1]

def digest(path):
    with path.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()

def evaluate_fold(parts, args, fold, future=False):
    fold.mkdir(parents=True,exist_ok=True)
    tr,va,ev=parts
    for p in parts[:2]+([] if future else [ev]):
        if not np.isfinite(p['y']).all(): raise ValueError('Missing labels')
    for name,p in zip(['train','validation','forecast' if future else 'test'],parts):
        p['meta'].to_csv(fold/f'{name}_index.csv',index=False)
    x=tr['x']; y=tr['y']; f=x.shape[-1]
    base=[p['x'].mean(1) for p in parts]
    preds={'historical_mean':(base[1],base[2]), 'persistence':(va['x'][:,-1],ev['x'][:,-1])}
    ridge=Ridge(alpha=1).fit(x.reshape(len(x),-1),y-base[0]); joblib.dump(ridge,fold/'residual_ridge.joblib')
    preds['residual_ridge']=tuple(np.clip(base[i]+ridge.predict(parts[i]['x'].reshape(len(parts[i]['x']),-1)),0,1) for i in [1,2])
    modes={'residual_transformer':[np.zeros((len(p['x']),0),np.float32) for p in parts]}; transforms={}
    if args.with_text:
        encode_docs(parts); modes['transformer_text'],transforms['text']=compact(parts,'text')
    if args.with_visual:
        modes['transformer_visual'],transforms['visual']=compact(parts,'visual')
    if args.with_text and args.with_visual:
        modes['transformer_multimodal']=[np.concatenate([a,b],axis=1) for a,b in zip(modes['transformer_text'],modes['transformer_visual'])]
    joblib.dump(transforms,fold/'pca.joblib')
    for name,aux in modes.items():
        runs=[]
        for seed in args.seeds:
            v,e,state=fit(parts,aux,args.epochs,seed,args.device,fold/f'{name}_{seed}_history.csv')
            torch.save({'state_dict':state,'n_features':f,'lookback':x.shape[1],'aux_dim':aux[0].shape[1]},fold/f'{name}_{seed}.pt'); runs.append((v,e))
        preds[name]=tuple(np.mean([r[i] for r in runs],axis=0) for i in [0,1])
        # Conservative shrinkage towards the strongest historical baseline. Weight selected on validation only.
        for w in [.25,.5,.75]:
            preds[f'{name}_blend_{w}']=tuple((1-w)*base[i+1]+w*preds[name][i] for i in [0,1])
    scores={name:float(np.abs(va['y']-v).mean()) for name,(v,e) in preds.items()}
    winner=min(scores,key=scores.get); print('Selected:',winner,'validation MAE:',scores[winner],flush=True)
    rows=[]; frames=[]
    for name,(v,e) in preds.items():
        for split,p,pred in [('validation',va,v),('forecast' if future else 'test',ev,e)]:
            if split!='forecast': rows.append({'model':name,'split':split,'selected':name==winner,**metrics(p['y'],pred)})
            frame=p['meta'].copy(); frame['model']=name; frame['split']=split; frame['selected']=name==winner
            for j,feature in enumerate(args.features):
                frame['pred_'+feature]=pred[:,j]; frame['baseline_'+feature]=p['x'].mean(1)[:,j]
                if split!='forecast': frame['actual_'+feature]=p['y'][:,j]
            frames.append(frame)
    (fold/'selection.json').write_text(json.dumps({'winner':winner,'validation_mae':scores,'features':args.features,'seeds':args.seeds,'train_samples':len(x),'validation_samples':len(va['x']),'evaluation_samples':len(ev['x'])},indent=2))
    return pd.DataFrame(rows),pd.concat(frames,ignore_index=True)

def run(args):
    data=args.data_dir; path=data/'collection_features.parquet'; C=pd.read_parquet(path); C=C[C.category.eq('ready-to-wear')].copy()
    EXCLUDED_FEATURES = {"leather_share", "floral_share"}
    args.features = [c for c in C.columns if c.endswith("_share") and c not in EXCLUDED_FEATURES]
    print("Final forecasting features:", args.features)
    print("Number of features:", len(args.features)); assert args.features and not C.duplicated(['brand_key','season','year']).any()
    V=pd.read_parquet(data/'visual_features.parquet') if args.with_visual else None
    if V is not None:
        V=V[V.category.eq('ready-to-wear')]; assert not V.duplicated(['brand_key','season','year']).any()
    years=sorted(map(int,C.year.unique())); latest=max(years); out=args.output_dir; out.mkdir(parents=True,exist_ok=True)
    args.device=args.device if args.device!='auto' else ('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')
    print('Device:',args.device,'observed years:',years[0],latest,flush=True)
    if args.future_year is not None and args.future_year<=latest: raise ValueError('Forecast year must exceed latest observed year; use --years for retrospective targets.')
    targets=args.years or list(range(latest-4,latest+1)); future_year=args.future_year or latest+2
    all_metrics=[]; all_predictions=[]; skipped=[]
    for t,future in [(t,False) for t in targets]+[(future_year,True)]:
        # At forecast origin t-1 Jan 1, last permitted label year is t-2.
        v=t-2; trainyears=[j for j in years if j<=v-2]
        parts=[build(C,args.features,trainyears,args.lookback,args.min_tagged,V),build(C,args.features,[v],args.lookback,args.min_tagged,V),build(C,args.features,[t],args.lookback,args.min_tagged,V,future=future)]
        if any(p is None for p in parts):
            skipped.append({'target':t,'future':future,'reason':'No eligible contiguous panel for one or more splits'}); print('Skipping',skipped[-1],flush=True); continue
        print('Fold',t,'train through',v-2,'validation',v,'samples',[len(p['x']) for p in parts],flush=True)
        m,p=evaluate_fold(parts,args,out/f'fold_{t}',future); m['target_year']=t; m['evaluation_kind']='forecast_origin' if future else 'retrospective'; all_metrics.append(m); all_predictions.append(p)
    if not all_predictions: raise ValueError('No eligible folds; inspect dataset coverage.')
    pd.concat(all_metrics,ignore_index=True).to_csv(out/'metrics.csv',index=False)
    predictions=pd.concat(all_predictions,ignore_index=True)
    predictions.to_csv(out/'predictions.csv',index=False)
    selected=predictions[predictions.selected & predictions.split.isin(['test','forecast'])].copy()
    selected.to_csv(out/'selected_predictions.csv',index=False)
    ranks=[]
    for (year,season),g in selected.groupby(['target_year','season']):
        for f in args.features:
            pred=g['pred_'+f].mean(); base=g['baseline_'+f].mean()
            ranks.append(dict(year=year,season=season,attribute=f.removesuffix('_share'),model=g.model.iloc[0],predicted_share=pred,historical_share=base,change_pp=100*(pred-base),brands=g.brand_key.nunique()))
    if ranks:
        ranking=pd.DataFrame(ranks)
        ranking['rank_prevalence']=ranking.groupby(['year','season']).predicted_share.rank(ascending=False,method='min').astype(int)
        ranking['rank_growth']=ranking.groupby(['year','season']).change_pp.rank(ascending=False,method='min').astype(int)
        ranking.to_csv(out/'trend_rankings.csv',index=False)
    (out/'manifest.json').write_text(json.dumps({'observed_latest_year':latest,'requested_forecast_year':future_year,'skipped':skipped,'data_sha256':digest(path),'settings':vars(args),'warning':'Historical test periods previously inspected; retrospective only. Numeric availability approximated by season year, not verified publication timestamps. Equal-brand panel, not retail demand.'},default=str,indent=2))
    print('Saved',out,flush=True)

def main():
    p=argparse.ArgumentParser(); p.add_argument('--data-dir',type=Path,default=ROOT/'data'/'processed'); p.add_argument('--output-dir',type=Path,default=ROOT/'results'/'final'); p.add_argument('--years',type=int,nargs='+'); p.add_argument('--future-year',type=int); p.add_argument('--lookback',type=int,default=3); p.add_argument('--min-tagged',type=int,default=10); p.add_argument('--epochs',type=int,default=80); p.add_argument('--seeds',type=int,nargs='+',default=[42,43,44]); p.add_argument('--with-text',action='store_true'); p.add_argument('--with-visual',action='store_true'); p.add_argument('--device',choices=['auto','cpu','mps','cuda'],default='auto'); a=p.parse_args()
    if min(a.epochs,a.lookback,a.min_tagged)<1: p.error('positive settings required')
    run(a)
if __name__=='__main__': main()
