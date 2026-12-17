"""Experiment 2: residual forecasts and contextual editorial embeddings.
Place beside the original train.py and models.py. Validation-only model selection.
"""
import argparse, copy, json, random
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.decomposition import PCA
import joblib
from train import load_data, metrics, KEYS, SPLITS

class ResidualModel(nn.Module):
    def __init__(self, n, steps, text_dim=0, hidden=32):
        super().__init__()
        self.proj=nn.Linear(n,hidden)
        self.position=nn.Parameter(torch.zeros(1,steps,hidden))
        self.encoder=nn.TransformerEncoder(nn.TransformerEncoderLayer(hidden,4,hidden*2,dropout=.1,batch_first=True),1)
        self.text=nn.Sequential(nn.Linear(text_dim,16),nn.ReLU(),nn.Dropout(.1)) if text_dim else None
        self.head=nn.Linear(hidden+n+(16 if text_dim else 0),n)
        nn.init.zeros_(self.head.weight); nn.init.zeros_(self.head.bias)
    def forward(self,x,t):
        base=x.mean(dim=1)
        z=self.encoder(self.proj(x)+self.position).mean(dim=1)
        inputs=[z,base]
        if self.text is not None: inputs.append(self.text(t))
        return base+.1*self.head(torch.cat(inputs,dim=1))

def contextual(data,path,out):
    from sentence_transformers import SentenceTransformer
    model=SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2',device='cpu')
    text=pd.read_parquet(path/'historical_text.parquet')
    docs={}
    for s in SPLITS:
        sub=text.loc[text['split'].eq(s),KEYS+['historical_text']]
        docs[s]=data[s][2][KEYS].merge(sub,on=KEYS,how='left',validate='one_to_one',sort=False).historical_text.fillna('').astype(str).tolist()
    unique=list(dict.fromkeys(d.strip() for s in SPLITS for d in docs[s] if d.strip()))
    if not unique: raise ValueError('No editorial text available')
    chunks=[]; owners=[]
    for i,d in enumerate(unique):
        ids=model.tokenizer.encode(d,add_special_tokens=False)
        for start in range(0,len(ids),220):
            chunks.append(model.tokenizer.decode(ids[start:start+220])); owners.append(i)
    print('Encoding',len(chunks),'editorial chunks on CPU',flush=True)
    em=model.encode(chunks,batch_size=32,show_progress_bar=True,normalize_embeddings=True,convert_to_numpy=True)
    pooled=np.zeros((len(unique),em.shape[1]),dtype=np.float32); counts=np.zeros(len(unique))
    np.add.at(pooled,owners,em); np.add.at(counts,owners,1)
    pooled/=np.maximum(counts[:,None],1)
    lookup=dict(zip(unique,pooled)); dim=em.shape[1]
    raw={s:np.stack([lookup.get(d.strip(),np.zeros(dim,dtype=np.float32)) for d in docs[s]]) for s in SPLITS}
    present={s:np.array([bool(d.strip()) for d in docs[s]]) for s in SPLITS}
    tr=raw['train'][present['train']]
    if len(tr)<2: raise ValueError('Insufficient nonempty training reviews')
    pca=PCA(n_components=min(32,len(tr)-1,dim),random_state=42).fit(tr)
    joblib.dump(pca,out/'context_pca.joblib')
    result={}
    for s in SPLITS:
        z=pca.transform(raw[s]); z[~present[s]]=0
        result[s]=np.column_stack([z,present[s]]).astype('float32')
        print(s,'text coverage',present[s].mean())
    return result

def fit(data,txt,args,device,out,name,seed):
    torch.manual_seed(seed)
    x,y,_=data['train']; model=ResidualModel(x.shape[-1],x.shape[1],txt['train'].shape[1]).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.001)
    loader=DataLoader(TensorDataset(torch.from_numpy(x),torch.from_numpy(y),torch.from_numpy(txt['train'])),batch_size=64,shuffle=True,generator=torch.Generator().manual_seed(seed))
    def predict(s):
        model.eval(); xx=data[s][0]; result=[]
        with torch.no_grad():
            for start in range(0,len(xx),64):
                sl=slice(start,start+64)
                result.append(model(torch.from_numpy(xx[sl]).to(device),torch.from_numpy(txt[s][sl]).to(device)).clamp(0,1).cpu().numpy())
        return np.concatenate(result)
    # Epoch zero is the exact historical mean, included as a valid checkpoint.
    best=metrics(data['validation'][1],predict('validation'))['mae']; state=copy.deepcopy(model.state_dict()); wait=0; hist=[dict(epoch=0,validation_mae=best)]
    for epoch in range(1,args.epochs+1):
        model.train()
        for bx,by,bt in loader:
            bx,by,bt=bx.to(device),by.to(device),bt.to(device)
            opt.zero_grad(); pred=model(bx,bt); loss=nn.functional.l1_loss(pred,by); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(),1.0); opt.step()
        val=metrics(data['validation'][1],predict('validation'))['mae']; hist.append(dict(epoch=epoch,validation_mae=val))
        if epoch==1 or epoch%10==0: print(name,seed,epoch,val,flush=True)
        if val<best-1e-7: best=val; state=copy.deepcopy(model.state_dict()); wait=0
        else:
            wait+=1
            if wait>=12: break
    model.load_state_dict(state)
    torch.save(dict(state_dict={k:v.cpu() for k,v in state.items()},n=x.shape[-1],steps=x.shape[1],text_dim=txt['train'].shape[1],features=args.features),out/f'{name}_{seed}.pt')
    pd.DataFrame(hist).to_csv(out/f'{name}_{seed}_history.csv',index=False)
    return {s:predict(s) for s in ('validation','test') if s!='test' or args.exploratory_test}

def main():
    p=argparse.ArgumentParser(); p.add_argument('--data-dir',type=Path,default=Path(__file__).resolve().parent.parent/'data'/'processed'); p.add_argument('--output-dir',type=Path,default=Path(__file__).resolve().parent/'results_experiment2'); p.add_argument('--epochs',type=int,default=80); p.add_argument('--seeds',type=int,nargs='+',default=[42,43,44]); p.add_argument('--with-text',action='store_true'); p.add_argument('--exploratory-test',action='store_true'); p.add_argument('--device',choices=['auto','cpu','mps','cuda'],default='auto'); args=p.parse_args()
    if args.epochs<1: p.error('epochs must be positive')
    device=args.device if args.device!='auto' else ('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'); print('Device:',device)
    data,args.features=load_data(args.data_dir); out=args.output_dir; out.mkdir(parents=True,exist_ok=True)
    empty={s:np.zeros((len(data[s][0]),0),dtype='float32') for s in SPLITS}; modes={'residual_transformer':empty}
    if args.with_text: modes['residual_transformer_text']=contextual(data,args.data_dir,out)
    splits=['validation']+(['test'] if args.exploratory_test else [])
    rows=[]; predictions={}
    for s in splits:
        v=data[s][0].mean(axis=1); rows.append(dict(model='historical_mean',seed=-1,split=s,**metrics(data[s][1],v))); predictions[('historical_mean',s)]=v
    for name,txt in modes.items():
        runs=[]
        for seed in args.seeds:
            random.seed(seed); np.random.seed(seed); pr=fit(data,txt,args,device,out,name,seed); runs.append(pr)
            for s,v in pr.items(): rows.append(dict(model=name,seed=seed,split=s,**metrics(data[s][1],v)))
        for s in splits:
            v=np.mean([r[s] for r in runs],axis=0); predictions[(name,s)]=v; rows.append(dict(model=name,seed=-1,split=s,**metrics(data[s][1],v)))
    table=pd.DataFrame(rows); table.to_csv(out/'metrics.csv',index=False)
    summary=table[table.seed.eq(-1)].copy(); summary.to_csv(out/'ensemble_metrics.csv',index=False)
    winner=summary[summary.split.eq('validation')].sort_values('mae',kind='stable').iloc[0].model
    for s in splits:
        df=data[s][2].copy()
        for j,f in enumerate(args.features):
            df['actual_'+f]=data[s][1][:,j]
            for name in ['historical_mean',*modes]: df[name+'_'+f]=predictions[(name,s)][:,j]
        df.to_csv(out/f'{s}_predictions.csv',index=False)
    (out/'run_config.json').write_text(json.dumps(dict(selected_model=winner,features=args.features,seeds=args.seeds,epochs=args.epochs,exploratory_test=args.exploratory_test,device=device),indent=2))
    print(summary.to_string(index=False)); print('Selected by validation MAE:',winner); print('Saved:',out)
if __name__=='__main__': main()
