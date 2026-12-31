"""Rebuild the checks in a new directory. Uses Python with assertions enabled."""
from pathlib import Path
import os,subprocess,shutil,sys
from concurrent.futures import ThreadPoolExecutor
SRC=Path(__file__).resolve().parent
OUT=Path(sys.argv[1] if len(sys.argv)>1 else 'replay').resolve()
if not __debug__:raise SystemExit("Use Python with assertions on")
if OUT.exists():raise SystemExit("Choose a new directory as first argument.")
OUT.mkdir(parents=True)
shutil.copytree(SRC/'code',OUT/'code',ignore=shutil.ignore_patterns('__pycache__'))
for d in ('data','logs','figures'): (OUT/d).mkdir()
env=os.environ.copy()
env.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MPLBACKEND='Agg',MPLCONFIGDIR=str(OUT/'mpl'),PYTHONDONTWRITEBYTECODE='1')
def run(name):
    args=[sys.executable,'-B','code/'+name+'.py']
    if name.startswith('recapture'):args+=['--save']
    if name=='check_four':args+=['data/four_parameters.csv']
    with (OUT/'logs'/(name+'.log')).open('w') as f:
        ret=subprocess.call(args,cwd=OUT,env=env,stdout=f,stderr=subprocess.STDOUT)
    print(name, 'PASS' if ret==0 else 'FAIL', flush=True)
    return ret==0
if __name__=='__main__':
    names=[f.stem for f in sorted((OUT/'code').glob('*.py')) if f.stem not in ('scattering','compute','check_four')]
    with ThreadPoolExecutor(3) as pool:
        ok=list(pool.map(run,names))
    if (OUT/'code/check_four.py').exists():ok.append(run('check_four'))
    if not all(ok):raise SystemExit("Check failed. Inspect logs in "+str(OUT))
    # Byte matches are convenient for verifying a frozen environment. Different
    # architectures can yield last-place differences even when checks pass.
    for f in sorted((SRC/'data').glob('*.csv')):
        g=OUT/'data'/f.name
        if not g.exists():print(f.name,'not regenerated')
        elif g.read_bytes()!=f.read_bytes():print(f.name,'differs, compare rounding and platform')
    print("All",len(ok),"entry points completed.")
