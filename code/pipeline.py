"""Frozen inputs are included. Run from the extracted directory."""
import os,sys,subprocess
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
from batch import root,json,work,st,replay
def cmd(*args):subprocess.run([sys.executable,'-B',*args],cwd=root,check=True)
if __name__=='__main__':
 os.chdir(root)
 if 'solve' in sys.argv:cmd('extend.py')
 jobs=sum((json.load(open(fn+'.json')) for fn in ('models','extra','carry','r','local','fine','followup')),[])
 if 'solve' in sys.argv:
  todo=[]
  for m in jobs:
   path=root/'certificates'/m['stage']/(m['case']+'.json.gz')
   if path.exists() and st.read_record(path)['replay']=='certified':continue
   todo.append(m)
  with ProcessPoolExecutor(int(os.environ.get('WORKERS','6'))) as pool:
   for task in as_completed([pool.submit(work,j) for j in todo]):print(task.result(),flush=True)
 if 'verify' in sys.argv or 'solve' in sys.argv:
  with ProcessPoolExecutor(int(os.environ.get('WORKERS','6'))) as pool,open('current_replay.txt','w') as out:
   for task in as_completed([pool.submit(replay,j) for j in jobs]):
    k,status=task.result()
    if status!='certified': raise ValueError(k)
    print(k,status,file=out,flush=True)
  print('Replayed',len(jobs))
 if 'solve' in sys.argv:cmd('run.py')
 if 'verify' in sys.argv or 'solve' in sys.argv:cmd('run.py','verify')
 for script in ('export.py','tables.py','proof.py','sim/check.py','queue/verify.py','detail.py','accounting.py','oneway_eval.py','compare.py','report7.py','plot.py'):
  cmd(script)
