"""Create new, separate results. Run inside the extracted replication package."""
import argparse,os,sys,subprocess
from pathlib import Path
from tempfile import mkdtemp
from datetime import datetime
root=Path(__file__).resolve().parent
sys.path[:0]=[str(root/'src'),str(root/'data')]
os.environ['TOKENIZERS_PARALLELISM']='false'
os.environ['HF_HUB_DISABLE_XET']='1'
os.chdir(root)
from prepare_data import prepare
from study import run
from tune import tune
from analysis_tables import *
from extras import sweep,fit
from verify import check_optimizer,check_intervals,check_extremal,check_cache
from probes import probes
from generate import rollout
from calibrate import calibration
import torch
p=argparse.ArgumentParser()
p.add_argument('--device',default='cpu',choices=['cpu','cuda'])
device=p.parse_args().device
dest=Path(mkdtemp(prefix='replication_',dir=root))
print('New run',dest,flush=True)
prepare(root/'data')
check_optimizer();check_intervals();check_extremal()
for key in NAMES:
    torch.set_num_threads(1)
    check_cache(key,device)
    torch.set_num_threads(2)
    tune(key,device=device,dest=dest)
    run(key,device=device,dest=dest)
    if key!='qwen':run(key,48,8,device,dest,['wiki'],stress=True)
calibration(dest,device)
torch.set_num_threads(1)
sweep(dest,device);fit(dest,device);probes(dest,device);rollout(dest,device)
stats,ci=analyze(dest)
theory_figure(dest);route_figure(dest,dest);empirical_figure(stats,ci,dest);path_figure(dest,dest)
print('Completed',dest)

