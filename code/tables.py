from batch import *
import pandas as pd
import numpy as np
from model.network import Network
g=pd.read_csv('data/grid.csv')
def tight(df):
 for filename in ['local','fine']:
  d=pd.read_csv('data/'+filename+'.csv')
  d=d[d.case.str.match('(?:surge-|steady-)F[12]-[45]0-|(?:surge-)?narrow-F')]
  for _,r in d.iterrows():
   wh=(df.lam==r.lam)&(df.d1==r.d1)&(df.d2==r.d2)&(df.regime==r.regime)
   assert sum(wh)==1
   for k in df.columns:
    if k not in ['season','group'] and k in r:df.loc[wh,k]=r[k]
 return df
g=tight(g);g.to_csv('data/grid_refined.csv',index=False)
d=g.set_index(['season','d1','d2','regime'])
def signs(a,b,field):
 return np.select([b[field+'_lo']>a[field+'_hi']+1e-7,b[field+'_hi']<a[field+'_lo']-1e-7,(b[field+'_hi']-a[field+'_lo']<1e-7)&(a[field+'_hi']-b[field+'_lo']<1e-7)],['up','down','flat'],default='open')
a=d.xs('F1',level='regime');b=d.xs('F2',level='regime')
df=pd.DataFrame(index=a.index)
for f in ['total','x_E']:df[f]=signs(a,b,f)
df['dJ']=b.lower-a.lower; df['dJ_lb']=b.lower-a.upper;df['DX']=b.X-a.X;df['DE']=b.xE-a.xE
df.loc[df.reset_index().d2.values==.15,'DE']=np.nan
df['A']=a.case;df['B']=b.case;df.to_csv('data/matched.csv')
print(pd.crosstab([df.index.get_level_values(0),df.total],df.x_E))
print(df[df.total.eq('up')&df.x_E.eq('down')].round(3))
print(df.groupby('season').dJ_lb.agg(['min','median','max']))
rows=[]
for file in ['models','extra','carry','r','local','fine','followup']:
 for m in json.load(open(file+'.json')):
  p=root/'certificates'/m['stage']/(m['case']+'.json.gz')
  b=st.read_record(p)
  assert b['replay']=='certified' and F(b['gap_exact'])<=F(m['epsilon'])<=F('0.1')
  rows.append(dict(case=m['case'],stage=m['stage'],certificate=p.relative_to(root),gap=b['gap'],source=m['source'],status=b['replay'],target=m['epsilon'],ID=key(b['parameters'])+str(b['fixed_kv'])))
z=pd.DataFrame(rows);print(len(z),z.ID.nunique(),z.gap.max());z['unique_spec']=pd.factorize(z.ID)[0]+1
z.drop(columns='ID').to_csv('data/solver_status.csv',index=False)
c=pd.read_csv('data/carry.csv');x=pd.read_csv('data/extra.csv')
out=[]
for _,row in c[c.case.str.endswith('keep')].iterrows():
 name=row.origin;kv=row.kv
 alt=st.read_record(root/f'certificates/extra/{name}.json.gz')
 a=alt['allocations'][kv-1];base=name.rsplit('-',1)[0]+'-full'
 full=st.read_record(root/f'certificates/extra/{base}.json.gz')
 n=Network(**full['parameters'])
 xf=list(map(F,a['witness']['trial_x']));lv,lf=n.load(xf)
 price1,price2=map(F,a['witness']['price'])
 assert max(F(alt['lower_exact'])-F(a['lower']),0)<=F('.01')
 re=c[c.case==row['case'].replace('keep','reprice')].iloc[0]
 z=x[x.case==base].iloc[0]
 out.append(dict(source=name,kv=kv,pv=float(price1),pf=float(price2),old_X=float(sum(xf)),old_E=float(xf[2]),old_J=float(F(a['lower'])),new_lv_fixed_flow=float(lv),new_lf_fixed_flow=float(lf),over_capacity=lv>=kv*54 or lf>=(18-kv)*54,keep_J=row.objective,keep_X=row.X,keep_E=row.xE,reprice_J=re.objective,reprice_X=re.X,reprice_E=re.xE,full_J=z.objective,full_X=z.X,full_E=z.xE,loss_lo=z.lower-row.upper,loss_hi=z.upper-row.lower))
df=pd.DataFrame(out);df.to_csv('data/transfer.csv',index=False)
print(df[df.source.str.endswith('two')][['source','kv','old_X','new_lv_fixed_flow','new_lf_fixed_flow','over_capacity','keep_J','reprice_J','full_J']].round(2).to_string(index=False))
