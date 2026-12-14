from pathlib import Path
import sys,os,json,csv
from concurrent.futures import ProcessPoolExecutor,as_completed
from fractions import Fraction as F
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root/'engine'))
import run_stage4 as st
from experiments.stage4_design import setting,PRICES,CLINICAL
st.RESULTS=root
def jobs():
 for tag,route in [('P',('.15','.40','.35','.15','.05','.25')),('R',CLINICAL['new']),('O',('.15','.15',0,'.15',0,'.25')),('Z',('.15','.15',0,'.15','.05','.25'))]:
  for f in PRICES:
   for a in (['S','W','P','F'] if tag in 'PR' else ['F']):
    m=setting(route,(572,0 if a=='S' else 30),f,ledger=a if a in 'WP' else 'full')
    yield dict(case=tag+'-'+f+'-'+a,stage='diagnostics',model=m.record(),epsilon='0.001' if tag=='P' and a=='F' and f in ('F1','F2') else '0.01',fixed_kv=None)
def verify(job):
 b=st.read_record(root/'certificates/diagnostics'/(job['case']+'.json.gz'))
 assert b['parameters']==job['model'] and st.verify(b)=='certified' and F(b['gap_exact'])<=F(job['epsilon'])
 return job['case'],'certified'
if __name__=='__main__':
 with ProcessPoolExecutor(int(os.environ.get('WORKERS','6'))) as ex:
  for r in as_completed([ex.submit(verify,j) if 'verify' in sys.argv else ex.submit(st.run_one,(j,None,300000)) for j in jobs()]):
   print(*r.result(),flush=True)
