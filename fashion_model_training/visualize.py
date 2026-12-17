"""Summarize selected forecasts as equal-brand panel prevalence and emerging changes."""
import argparse
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

def main():
    p=argparse.ArgumentParser(); p.add_argument('--results',type=Path,required=True); a=p.parse_args(); d=pd.read_csv(a.results/'predictions.csv'); features=[c[5:] for c in d if c.startswith('pred_')]; rows=[]
    for (year,season),g in d.groupby(['target_year','season']):
        for f in features:
            pred=g['pred_'+f].mean(); base=g['baseline_'+f].mean(); rows.append(dict(year=year,season=season,attribute=f.removesuffix('_share'),predicted_share=pred,historical_share=base,change_pp=100*(pred-base),brands=g.brand_key.nunique()))
    t=pd.DataFrame(rows); t['rank_prevalence']=t.groupby(['year','season']).predicted_share.rank(ascending=False,method='min').astype(int); t['rank_growth']=t.groupby(['year','season']).change_pp.rank(ascending=False,method='min').astype(int); t.to_csv(a.results/'trend_rankings.csv',index=False)
    for (year,season),g in t.groupby(['year','season']):
        g=g.sort_values('predicted_share'); fig,ax=plt.subplots(figsize=(8,5)); ax.barh(g.attribute,100*g.predicted_share); ax.set(xlabel='Predicted prevalence (%)',title=f'{year} {season} — equal-brand panel ({g.brands.iloc[0]} brands)'); fig.tight_layout(); fig.savefig(a.results/f'trends_{year}_{season}.png',dpi=150); plt.close(fig)
        g=g.sort_values('change_pp'); fig,ax=plt.subplots(figsize=(8,5)); ax.barh(g.attribute,g.change_pp); ax.axvline(0); ax.set(xlabel='Change versus historical mean (percentage points)',title=f'{year} {season} — emerging attributes'); fig.tight_layout(); fig.savefig(a.results/f'changes_{year}_{season}.png',dpi=150); plt.close(fig)
    print(t.sort_values(['year','season','rank_prevalence']).to_string(index=False))
if __name__=='__main__': main()
