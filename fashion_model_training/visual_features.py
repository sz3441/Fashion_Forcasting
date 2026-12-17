"""Align published FashionCLIP embeddings with FashionDB sample URLs (no image downloads)."""
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
from huggingface_hub import hf_hub_download

def main():
    p=argparse.ArgumentParser(); p.add_argument('--data-dir',type=Path,default=Path(__file__).resolve().parents[1]/'data'); p.add_argument('--confirm-permitted-use',action='store_true'); p.add_argument('--revision'); a=p.parse_args()
    if not a.confirm_permitted_use: p.error('Review dataset and underlying image/embedding usage rights first; pass --confirm-permitted-use only if permitted.')
    raw=a.data_dir/'raw'; out=a.data_dir/'processed'; out.mkdir(parents=True,exist_ok=True)
    manifest=json.loads((raw/'manifest.json').read_text()) if (raw/'manifest.json').exists() else {}
    rev=a.revision or manifest.get('fashion',{}).get('revision')
    if not rev: raise ValueError('Supply the verified FashionDB revision matching your raw parquet with --revision.')
    def fetch(name): return hf_hub_download('traopia/FashionDB',name,repo_type='dataset',revision=rev)
    E=np.load(fetch('fashion_clip.npy'),mmap_mode='r',allow_pickle=False)
    U = np.load(fetch('image_urls.npy'), allow_pickle=True)
    print("URL array shape:", U.shape)
    print("Embedding array shape:", E.shape)
    print("Original URL dtype:", U.dtype)
    if U.ndim != 1:
        raise ValueError(f"Unexpected URL array shape: {U.shape}")
    if not all(isinstance(u, str) for u in U):
        raise ValueError("Unexpected non-string values in URL array")
    U = U.astype(str)
    print("Converted URL dtype:", U.dtype)
    print("Sample URLs:", U[:3])
    if U.ndim!=1 or E.ndim!=2 or len(U)!=len(E) or U.dtype.kind not in 'US': raise ValueError(f'Unverified array layout {U.shape}, {E.shape}; inspect upstream mapping before proceeding.')
    U=U.astype(str); idx=pd.Series(np.arange(len(U)),index=U); idx=idx[~idx.index.duplicated(keep=False)]
    F = pd.read_parquet(raw / 'fashion.parquet', columns=['URL', 'image_urls_sample_fixed'])
    F = F.rename(columns={'image_urls_sample_fixed': 'image_urls_sample'})
    C=pd.read_parquet(out/'fashion_clean.parquet'); C=C[C.collection_url.notna() & ~C.duplicated(['brand_key','year','season','category'],keep=False)]
    F=F[F.URL.notna() & ~F.URL.duplicated(keep=False)].merge(C,left_on='URL',right_on='collection_url',validate='one_to_one')
    rows=[]
    for r in F.itertuples():
        if not isinstance(r.image_urls_sample,(list,tuple,np.ndarray)): continue
        ids=idx.reindex(list(dict.fromkeys(str(u) for u in r.image_urls_sample))).dropna().astype(int).to_numpy()
        if not len(ids): continue
        v=np.asarray(E[ids],dtype=np.float32); v=v[np.isfinite(v).all(axis=1)]
        if not len(v): continue
        v=v/np.maximum(np.linalg.norm(v,axis=1,keepdims=True),1e-8)
        rows.append(dict(brand_key=r.brand_key,year=r.year,season=r.season,category=r.category,publish_date=r.publish_date,embedding=v.mean(axis=0).tolist(),n_images=len(v)))
    if not rows: raise ValueError('No exact URL matches; do not assume row order.')
    pd.DataFrame(rows).to_parquet(out/'visual_features.parquet',index=False)
    print('Aligned collections:',len(rows),'of',len(F),'revision',rev)
    (out/'visual_manifest.json').write_text(json.dumps({'revision':rev,'matched':len(rows),'eligible':len(F),'alignment':'exact sample image URLs; ambiguous URLs excluded'},indent=2))
if __name__=='__main__': main()
