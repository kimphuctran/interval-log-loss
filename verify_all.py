"""Audit an extracted copy of the archived measurements. Does not load models."""
from pathlib import Path
import subprocess,sys,os,tempfile,shutil
import numpy as np
import pandas as pd
root=Path(__file__).resolve().parent
env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
with tempfile.TemporaryDirectory() as tmp:
    path=Path(tmp)/'audit'
    path.mkdir()
    for folder in ('src','recorded','compare','lastword','thermal','longrun'):
        for file in (root/folder).rglob('*'):
            rel=file.relative_to(root)
            if (file.is_file() and not file.is_symlink() and file.suffix in {'.py','.csv','.gz','.json'}
                    and not any(part.startswith('.') for part in rel.parts)):
                (path/rel).parent.mkdir(exist_ok=True,parents=True)
                shutil.copyfile(file,path/rel)
    for script in ('audit.py','tablegen.py'):
        shutil.copyfile(root/script,path/script)
    for job in ['src/interval.py','src/verify_sharp.py','audit.py','tablegen.py','compare/verify_results.py','thermal/audit.py','longrun/audit.py','longrun/paired.py']:
        print('Checking',job,flush=True)
        subprocess.run([sys.executable,*job.split()],check=True,cwd=path,env=env)
    a=pd.read_csv(path/'lastword/lastword.csv')
    b=pd.read_csv(path/'lastword/summary.csv').set_index('method')
    assert a.id.nunique()==len(a)==512
    print(a.columns.tolist())
    for method in ['ref','prop','ray','filter']:
        assert int(a[method+'_correct'].sum())==b.loc[method,'correct']
        assert np.isclose(a[method+'_nll'].mean(),b.loc[method,'nll'])
    print('All checks completed without downloading checkpoints or input texts.')

