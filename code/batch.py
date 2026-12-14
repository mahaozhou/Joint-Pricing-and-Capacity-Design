from run import *
from pathlib import Path
from experiments.stage4_design import setting,SEASONS,CLINICAL,PRICES
def key(m):return json.dumps(m,sort_keys=True)
def work(m):return st.run_one((m,None,300000))
def replay(m):
 b=st.read_record(root/'certificates'/m['stage']/(m['case']+'.json.gz'))
 assert b['parameters']==m['model'] and b['fixed_kv']==m.get('fixed_kv') and F(b['gap_exact'])<=F(m['epsilon'])
 return m['case'],st.verify(b)
