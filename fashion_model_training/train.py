"""Train and compare next eligible same-season trend-share forecasts."""
import argparse, copy, json, random
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.decomposition import TruncatedSVD
from scipy.stats import spearmanr
import joblib
from models import TrendModel

SPLITS = ('train','validation','test')
KEYS = ['brand_key','season','target_year']
def load_data(path):
    data={}; features=None; shape=None
    for split in SPLITS:
        p=path/f'{split}.npz'; idx=path/f'{split}_index.csv'
        if not p.exists() or not idx.exists():
            raise FileNotFoundError(f'Missing {p} or {idx}. Run all cells of Fashion_Trend_Data_Cleaning.ipynb first.')
        with np.load(p,allow_pickle=False) as z:
            x,y,f=z['X'].astype('float32'),z['y'].astype('float32'),z['features'].astype(str).tolist()
        m=pd.read_csv(idx)
        if x.ndim!=3 or y.shape!=(len(x),x.shape[-1]) or len(f)!=x.shape[-1] or len(m)!=len(x) or not len(x):
            raise ValueError(f'Invalid shapes in {split}: {x.shape}, {y.shape}, {len(m)}')
        if not np.isfinite(x).all() or not np.isfinite(y).all() or x.min()<0 or x.max()>1 or y.min()<0 or y.max()>1:
            raise ValueError(f'Invalid shares in {split}')
        if features is not None and (features!=f or shape!=x.shape[1:]): raise ValueError('Feature or shape mismatch')
        if m.duplicated(KEYS).any() or not (m.history_end<=m.target_year-2).all() or not m['split'].eq(split).all(): raise ValueError(f'Invalid metadata in {split}')
        features,shape=f,x.shape[1:]; data[split]=(x,y,m)
        print(split,x.shape,y.shape,'target years',m.target_year.min(),m.target_year.max())
    for a,b in zip(SPLITS,SPLITS[1:]):
        if data[a][2].target_year.max()>=data[b][2].target_year.min(): raise ValueError('Chronological split violation')
    return data,features

def text_features(data,path,out):
    text=pd.read_parquet(path/'historical_text.parquet')
    docs={}
    for s in SPLITS:
        t=text.loc[text['split'].eq(s),KEYS+['historical_text']]
        merged=data[s][2][KEYS].merge(t,on=KEYS,how='left',validate='one_to_one',sort=False)
        docs[s]=merged.historical_text.fillna('').astype(str).tolist()
        print(s,'nonempty text fraction',np.mean([bool(x.strip()) for x in docs[s]]))
    v=TfidfVectorizer(max_features=5000,min_df=1,ngram_range=(1,2),sublinear_tf=True)
    tr=v.fit_transform(docs['train'])
    if min(tr.shape)<2: raise ValueError('Not enough training text for multimodal model')
    svd=TruncatedSVD(n_components=min(64,tr.shape[0]-1,tr.shape[1]-1),random_state=42)
    svd.fit(tr)
    joblib.dump((v,svd),out/'text_encoder.joblib')
    return {s:svd.transform(v.transform(docs[s])).astype('float32') for s in SPLITS}

def metrics(y,p):
    k=min(3,y.shape[1]); cor=[]; hits=[]
    for a,b in zip(y,p):
        if np.ptp(a)>0 and np.ptp(b)>0: cor.append(float(spearmanr(a,b).statistic))
        hits.append(len(set(np.argsort(-a,kind='stable')[:k]) & set(np.argsort(-b,kind='stable')[:k]))/k)
    return dict(mae=float(np.abs(y-p).mean()),rmse=float(np.sqrt(np.mean((y-p)**2))),spearman=float(np.mean(cor)) if cor else None,precision_at_3=float(np.mean(hits)))

def train_nn(kind,data,txt,args,device,out,name):
    torch.manual_seed(args.seed)
    x,y,_=data['train']; dim=txt['train'].shape[1]
    model=TrendModel(kind,x.shape[2],x.shape[1],args.hidden,dim).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=1e-4)
    loader=DataLoader(TensorDataset(torch.from_numpy(x),torch.from_numpy(y),torch.from_numpy(txt['train'])),batch_size=args.batch_size,shuffle=True,generator=torch.Generator().manual_seed(args.seed))
    def predict(s):
        model.eval(); xx=data[s][0]; result=[]
        with torch.no_grad():
            for start in range(0,len(xx),args.batch_size):
                sl=slice(start,start+args.batch_size)
                result.append(model(torch.from_numpy(xx[sl]).to(device),torch.from_numpy(txt[s][sl]).to(device)).cpu().numpy())
        return np.concatenate(result)
    best=float('inf'); wait=0; history=[]; state=None
    for epoch in range(1,args.epochs+1):
        model.train(); total=0
        for bx,by,bt in loader:
            bx,by,bt=bx.to(device),by.to(device),bt.to(device)
            opt.zero_grad(); loss=nn.functional.mse_loss(model(bx,bt),by); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(),1.0); opt.step(); total+=loss.item()*len(bx)
        val=metrics(data['validation'][1],predict('validation'))['mae']; history.append(dict(epoch=epoch,train_mse=total/len(x),validation_mae=val))
        if epoch==1 or epoch%10==0: print(name,epoch,'validation MAE',round(val,5),flush=True)
        if val<best-1e-7:
            best=val; wait=0; state=copy.deepcopy({k:v.detach().cpu() for k,v in model.state_dict().items()})
        else:
            wait+=1
            if wait>=args.patience: break
    if state is None: raise RuntimeError('No valid checkpoint')
    model.load_state_dict(state)
    torch.save(dict(state_dict=state,kind=kind,n_features=x.shape[2],lookback=x.shape[1],hidden=args.hidden,text_dim=dim),out/f'{name}.pt')
    pd.DataFrame(history).to_csv(out/f'{name}_history.csv',index=False)
    return {s:predict(s) for s in ('validation','test')}

def main():
    p=argparse.ArgumentParser(); p.add_argument('--data-dir',type=Path,default=Path(__file__).resolve().parent.parent/'data'/'processed'); p.add_argument('--output-dir',type=Path,default=Path(__file__).resolve().parent/'results'); p.add_argument('--epochs',type=int,default=80); p.add_argument('--patience',type=int,default=12); p.add_argument('--batch-size',type=int,default=64); p.add_argument('--hidden',type=int,default=32); p.add_argument('--lr',type=float,default=.001); p.add_argument('--seed',type=int,default=42); p.add_argument('--device',choices=['cpu','mps','cuda','auto'],default='auto'); p.add_argument('--with-text',action='store_true'); args=p.parse_args()
    if args.hidden%4 or min(args.epochs,args.patience,args.batch_size,args.hidden)<=0: p.error('Positive settings required; hidden must be divisible by 4')
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device=args.device if args.device!='auto' else ('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'); print('Device:',device)
    data,features=load_data(args.data_dir); out=args.output_dir; out.mkdir(parents=True,exist_ok=True)
    empty={s:np.zeros((len(data[s][0]),0),dtype='float32') for s in SPLITS}
    preds={}; x,y,_=data['train']; ridge=Ridge(alpha=1).fit(x.reshape(len(x),-1),y); joblib.dump(ridge,out/'ridge.joblib')
    preds['persistence']={s:data[s][0][:,-1] for s in ('validation','test')}
    preds['historical_mean']={s:data[s][0].mean(axis=1) for s in ('validation','test')}
    preds['ridge']={s:np.clip(ridge.predict(data[s][0].reshape(len(data[s][0]),-1)),0,1) for s in ('validation','test')}
    for kind in ('mlp','lstm','transformer'): preds[kind]=train_nn(kind,data,empty,args,device,out,kind)
    if args.with_text:
        txt=text_features(data,args.data_dir,out)
        preds['lstm_text']=train_nn('lstm',data,txt,args,device,out,'lstm_text')
    rows=[]
    for name,pr in preds.items():
        for s,v in pr.items(): rows.append(dict(model=name,split=s,**metrics(data[s][1],v)))
    table=pd.DataFrame(rows); table.to_csv(out/'metrics.csv',index=False)
    winner=table.loc[table.split.eq('validation')].sort_values('mae').iloc[0].model
    print(table.to_string(index=False)); print('Selected using validation MAE:',winner)
    for s in ('validation','test'):
        df=data[s][2].copy()
        for j,f in enumerate(features):
            df['actual_'+f]=data[s][1][:,j]
            for name,pr in preds.items(): df[name+'_'+f]=pr[s][:,j]
        df.to_csv(out/f'{s}_predictions.csv',index=False)
    (out/'run_config.json').write_text(json.dumps(dict(selected_model=winner,features=features,settings={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},device=device),indent=2))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    ax=table.pivot(index='model',columns='split',values='mae').plot.bar(figsize=(9,5)); ax.set_ylabel('Mean absolute error (share)'); ax.figure.tight_layout(); ax.figure.savefig(out/'model_comparison.png',dpi=150); plt.close(ax.figure)
    df=pd.read_csv(out/'test_predictions.csv'); rows=[]
    for f in features:
        actual=df['actual_'+f]; pred=df[winner+'_'+f]; rows.append(dict(attribute=f,mae=float(np.abs(actual-pred).mean()),actual_mean=actual.mean(),predicted_mean=pred.mean()))
    pd.DataFrame(rows).to_csv(out/'test_attribute_metrics.csv',index=False)
    print('Saved results in',out)
if __name__=='__main__': main()
