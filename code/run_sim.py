from batch import *
from cpp_compile import compile_cpp
from simulation import run_des as ds
from experiments.metrics import evidence
from concurrent.futures import ThreadPoolExecutor
import subprocess,tempfile
def simulate():
 target=root/'sim/inputs/partial'
 designed=[]
 for name in ('condition-12-16','price-B-55'):
  b=st.read_record(root/f'certificates/extra/{name}.json.gz')
  e=evidence(b)
  assert e['side_E']==e['side_S']=='partial'
  designed.append(dict(case=name,parameters=b['parameters'],metrics=e,warmup=550,days=1250))
 target.mkdir(exist_ok=True)
 st.plain_json(target/'design.json',designed)
 with tempfile.TemporaryDirectory() as temp:
  exe=Path(temp)/'des.exe'
  compile_cpp(root/'engine/simulation/network_des.cpp',exe)
  for folder in (['des','des_extension_3','partial'] if 'all' in sys.argv else ['partial']):
   ds.DIR=root/'sim/inputs'/folder;(ds.DIR/'replications').mkdir(exist_ok=True)
   specs=json.load(open(ds.DIR/'design.json'))
   with ThreadPoolExecutor(max_workers=3) as pool:list(pool.map(ds.run,[(s,i,exe) for s in specs for i in range(1,31)]))
   ds.summarize(specs,30)
if __name__=='__main__': simulate()
