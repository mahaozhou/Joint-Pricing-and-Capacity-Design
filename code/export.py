from batch import *
from experiments.metrics import evidence
import pandas as pd
def extract(name):
 rows=[]
 for m in json.load(open(root/f'{name}.json')):
  path=root/'certificates'/m['stage']/(m['case']+'.json.gz')
  if not path.exists(): continue
  b=st.read_record(path);d=b['parameters'];e=evidence(b)
  assert m['model']==d
  r=dict(case=m['case'],origin=m['source'],regime=m.get('regime',''),season=m.get('season',''),K=d['K'],V=float(F(d['V'])),T=float(F(d['T'])),r=float(F(d['r'])),lam=float(F(d['demand'][0])),lamE=30,nu_v=54,nu_f=54,cv=112,cf=168,price=d['price'],visits=d.get('visits'),forced_e=d.get('forced_e',False),fixed_kv=m.get('fixed_kv'),lower=b['lower'],upper=b['upper'],gap=b['gap'],status=b['replay'],elapsed=b['seconds'],requested=m['epsilon'])
  r.update(dict(zip(['av','d1','d2','af','de','ae'],[float(F(x)) for x in d['routing']])))
  r.update({k:v for k,v in e.items() if k not in ('vi_exact','vi_enclosure','all_optima_enclosure')})
  for tag,box in b['optimal_envelope'].items():
   for end,v in zip(['lo','hi'],box):r[tag+'_'+end]=float(F(v))
  r['H']=round(r['de']+r['ae']-r['d2']-r['af'],9)
  rows.append(r)
 df=pd.DataFrame(rows)
 df.to_csv(root/f'data/{name}.csv',index=False,encoding='utf-8-sig')
 return df
if __name__=='__main__':
 for name in ['extra','carry','r','local','fine','followup','models']:
  df=extract(name);print(name,len(df),df.status.value_counts().to_dict())
  if name=='models':
   idx=pd.read_csv(root/'index.csv').merge(df.drop(columns=['regime','season']),on='case')
   idx[idx.group=='grid'].to_csv(root/'data/grid.csv',index=False)
   idx[idx.group.str.startswith('sweep')].to_csv(root/'data/checks.csv',index=False)
   idx[idx.group.str.startswith('base')].to_csv(root/'data/base.csv',index=False)
