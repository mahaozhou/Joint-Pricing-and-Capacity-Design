"""Isolate each run from the archived inputs. Run from the archive root."""
import argparse, os, shutil, subprocess, sys, time, json, platform
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def main():
    if not __debug__:raise SystemExit('Run without -O so certificate checks are active.')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode',choices=['exhibits','verify','smoke','simulations','solve','resume'],default='exhibits')
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--output-dir',type=Path)
    a=p.parse_args()
    if a.workers<1:p.error('workers must be positive')
    target=(a.output_dir or ROOT/('rebuilt-'+('solve' if a.mode=='resume' else a.mode))).resolve()
    if target==ROOT or any(target.is_relative_to(ROOT/n) for n in ('code','results','figures','exhibits')):p.error('Use a separate output directory.')
    work=target/'work'
    if a.mode=='resume':
        if not (work/'pipeline.py').exists() or not (target/'solve.flag').exists():p.error('Resume a solve output only.')
    else:
        if target.exists() and any(target.iterdir()):p.error('Choose an empty output folder, or use --mode resume for an interrupted solve.')
        target.mkdir(parents=True,exist_ok=True)
        shutil.copytree(ROOT/'code',work,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
        shutil.copytree(ROOT/'results',work,dirs_exist_ok=True,ignore=shutil.ignore_patterns('*.log','current_replay.txt','*.status.json','data','certificates' if a.mode=='solve' else 'unused'))
        (work/'data').mkdir(exist_ok=True)
        if a.mode=='solve':(target/'solve.flag').write_text('Frozen design, solved from model parameters without initial search trees.\n')
    env=dict(os.environ,WORKERS=str(a.workers),OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',PYTHONUTF8='1',PYTHONDONTWRITEBYTECODE='1',PYTHONOPTIMIZE='0',MPLBACKEND='Agg')
    timings={}
    def run(*args):
        t=time.monotonic()
        cmd=[sys.executable,'-B','-u',*args]
        print('Running',' '.join(args),flush=True)
        with (target/'execution.log').open('a',encoding='utf-8') as f:
            f.write(' '.join(args)+'\n');f.flush()
            subprocess.run(cmd,cwd=work,check=True,env=env,stdout=f,stderr=subprocess.STDOUT)
        timings[' '.join(args)]=round(time.monotonic()-t,3)
    start=time.monotonic()
    if a.mode=='smoke':run('smoke.py')
    if a.mode=='simulations':
        for part in ('des','des_extension_3','partial'):
            cache=work/'sim'/'inputs'/part/'replications'
            if cache.exists():shutil.rmtree(cache)
        run('run_sim.py','all')
        run('queue/run.py','queue/results','100',str(a.workers))
    if a.mode!='smoke':
        run('pipeline.py',*({'verify':['verify'],'solve':['solve'],'resume':['solve']}.get(a.mode,[])))
        run('verify_selected.py')
        run('build_exhibits.py')
        (target/'figs').rename(target/'figures') if not (target/'figures').exists() else shutil.copytree(target/'figs',target/'figures',dirs_exist_ok=True)
    info=dict(mode=a.mode,workers=a.workers,python=platform.python_version(),system=platform.system(),seconds=round(time.monotonic()-start,3),steps=timings)
    (target/'run.json').write_text(json.dumps(info,indent=2)+'\n',encoding='utf-8')
    print(info)
if __name__=='__main__':main()
