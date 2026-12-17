"""One entry point: prepare data, train/evaluate, export platform results."""
import argparse, subprocess, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent

def call(*args):
    print('Running:',*map(str,args),flush=True); subprocess.run([sys.executable,*map(str,args)],cwd=ROOT,check=True)

def main():
    p=argparse.ArgumentParser(); p.add_argument('--clean',action='store_true',help='Rerun the single cleaning notebook'); p.add_argument('--quick',action='store_true'); p.add_argument('--with-text',action='store_true'); p.add_argument('--with-visual',action='store_true',help='Use existing verified visual_features.parquet'); p.add_argument('--prepare-visual',action='store_true',help='Confirms permitted use of source embeddings and downloads them'); p.add_argument('--original-models',action='store_true',help='Also reproduce original MLP/LSTM/Transformer experiment'); p.add_argument('--future-year',type=int); p.add_argument('--years',type=int,nargs='+'); p.add_argument('--device',default='auto',choices=['auto','cpu','mps','cuda']); a=p.parse_args()
    data=ROOT/'data'/'processed'
    if a.clean or not (data/'collection_features.parquet').exists():
        import nbformat
        from nbclient import NotebookClient
        path=ROOT/'notebooks'/'Fashion_Trend_Data_Cleaning.ipynb'; n=nbformat.read(path,as_version=4)
        # Dependencies are installed from requirements, not from a running kernel.
        for cell in n.cells:
            if cell.cell_type=='code' and cell.source.lstrip().startswith('%pip install'): cell.source='# Dependencies installed by requirements.txt'
        client=NotebookClient(n,timeout=3600,kernel_name='python3',resources={'metadata':{'path':str(ROOT)}})
        try: client.execute()
        finally: nbformat.write(n,ROOT/'notebooks'/'Data_Cleaning_Executed.ipynb')
    if a.prepare_visual: call('fashion_model_training/visual_features.py','--confirm-permitted-use')
    out=ROOT/'results'/('quick' if a.quick else 'final')
    if a.original_models: call('fashion_model_training/train.py','--output-dir',ROOT/'results'/'original','--epochs',2 if a.quick else 80,'--device',a.device)
    cmd=['fashion_model_training/final_model.py','--output-dir',out,'--device',a.device]
    if a.quick: cmd+=['--epochs','2','--seeds','42']
    if a.with_text: cmd+=['--with-text']
    if a.with_visual or a.prepare_visual: cmd+=['--with-visual']
    if a.future_year: cmd+=['--future-year',str(a.future_year)]
    if a.years: cmd+=['--years',*map(str,a.years)]
    call(*cmd)
    print('Finished. Launch platform: python -m uvicorn app:app --host 127.0.0.1 --port 8000'); print('Results:',out)
if __name__=='__main__': main()
