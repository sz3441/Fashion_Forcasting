"""Optional original generated fashion concept, not a prediction or evidence."""
import argparse
from pathlib import Path
import pandas as pd

def main():
    p=argparse.ArgumentParser(); p.add_argument('--results',type=Path,required=True); p.add_argument('--year',type=int,required=True); p.add_argument('--season',required=True,choices=['spring','fall']); p.add_argument('--generate',action='store_true'); a=p.parse_args(); d=pd.read_csv(a.results/'trend_rankings.csv'); g=d[(d.year==a.year)&(d.season==a.season)].sort_values('rank_prevalence'); assert len(g), 'No forecast for requested year and season'
    top=', '.join(g.attribute.head(3)); growth=', '.join(g[g.change_pp>0].sort_values('rank_growth').attribute.head(3)); prompt=f'Original fashion editorial mood board, {a.season} collection concept, featuring {top}. '+(f'Explore emerging elements: {growth}. ' if growth else '')+'Four coordinated runway-inspired looks, neutral studio, no logos, no identifiable people, no text. Concept illustration only.'
    (a.results/f'moodboard_{a.year}_{a.season}_prompt.txt').write_text(prompt); print(prompt)
    if a.generate:
        import torch
        from diffusers import DiffusionPipeline
        device='mps' if torch.backends.mps.is_available() else ('cuda' if torch.cuda.is_available() else 'cpu'); pipe=DiffusionPipeline.from_pretrained('stable-diffusion-v1-5/stable-diffusion-v1-5',torch_dtype=torch.float32).to(device); pipe.enable_attention_slicing(); image=pipe(prompt,num_inference_steps=25,generator=torch.Generator(device='cpu').manual_seed(42)).images[0]; image.save(a.results/f'concept_{a.year}_{a.season}.png')
if __name__=='__main__': main()
