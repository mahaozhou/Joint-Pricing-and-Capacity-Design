"""Export each selected policy, the enclosing intervals, and the matched referral contrasts."""
from pathlib import Path
import pandas as pd
import numpy as np
root=Path('data')
def read(n):return pd.read_csv(root/(n+'.csv'))
def save(d,n):
 d.to_csv(root/(n+'.csv'),index=False,encoding='utf-8-sig')
g=read('grid_refined')
f=read('followup')
assert len(f)==207 and f.case.is_unique and (f.status=='certified').all() and (f.gap<=f.requested).all()
allrows=pd.concat([read(n) for n in ['extra','local','carry','followup']]).set_index('case')
t=[]
for a,k in zip([150,200,250,300,350,400],[2,2,3,3,4,4]):
 s={150:'ref-steady-F2-two',400:'joint-steady-F2-two'}.get(a,f'two-{a}')
 j={150:'ref-steady-F2-full',400:'steady-F2-40-35'}.get(a,f'full-{a}')
 w=allrows.loc[j]
 x=allrows.loc[s]
 assert x.kv==k and abs(x.X-602)<.01
 for mode,key in zip(['predict','retain','reprice','joint'],[s,f'{s}-{k}-keep',f'{s}-{k}-reprice',j]):
  z=allrows.loc[key]
  lv,lf=[sum(x['x'+i]*w[f'path_{i}_visits_{c}'] for i in 'vfE') for c in 'vf']
  t.append(dict(case=key,mode=mode,full_load_v_at_planned_entry=lv,full_load_f_at_planned_entry=lf,over_capacity=bool(lv>=54*k or lf>=54*(18-k)),**z[['d1','d2','kv','pv','pf','S','xE','X','xv','xf','objective','mandatory_sojourn_min','lower','upper','gap','total_lo','total_hi','x_E_lo','x_E_hi']]))
save(pd.DataFrame(t),'gradient')
m=read('matched')
assert len(m)==242
save(pd.crosstab([m.season,m.total],m.x_E).reset_index(),'quadrants')
save(g[(g.d1==.15)|(g.d2==.1)],'one_factor')
def matched(d,n):
 a,b=[d[d.regime==reg].sort_values(['d1','d2']).set_index(['d1','d2']) for reg in ['F1','F2']]
 assert a.index.equals(b.index) and a.index.is_unique
 t=pd.DataFrame(dict(case1=a.case,case2=b.case,k1=a.kv,k2=b.kv,possible1=a.contending_allocations,possible2=b.contending_allocations))
 for var,tag in [('X','total'),('xE','x_E')]:
  t['delta_'+var]=b[var]-a[var]
  t.loc[a.H==0,'delta_'+var]=np.nan if var=='xE' else t.loc[a.H==0,'delta_'+var]
  l=b[tag+'_lo']-a[tag+'_hi'];h=b[tag+'_hi']-a[tag+'_lo']
  t['min_'+var]=l;t['max_'+var]=h
  t['direction_'+var]=np.select([l>1e-7,h< -1e-7,(h<1e-7)&(l> -1e-7)],['up','down','flat'],default='open')
 save(t.reset_index(),n)
 return t.reset_index()
line=matched(pd.concat([g.query("season=='steady' & d1==.4 & regime!='F0'"),f[f.case.str.startswith('line-')]]).drop_duplicates(['d2','regime'],keep='last'),'line_040')
ed=matched(f[f.case.str.startswith(('edge-','tight-edge-'))].drop_duplicates(['d1','d2','regime'],keep='last'),'neighbors')
assert sum(ed.direction_X=='up')==6 and sum(ed.direction_X=='down')==1 and (ed.direction_xE=='down').all()
u=line.set_index('d2').loc[[.263,.264,.284,.285,.367,.368]]
assert list(u.direction_X)==['down','down','down','up','up','down']
assert list(u.direction_xE)==['flat']+['down']*5
print(u[['k1','k2','min_X','max_X','min_xE','max_xE']].to_string())
pen=pd.concat([read('r').query("lam==572 & ((d1==.4 & d2==.3) | (d1==.5 & d2==.4)) & (r==0 | r==40) & de==.05 & ae==.25"),f[f.case.str.startswith('pen-')]]).sort_values(['d1','regime','r'])
assert len(pen)==47
save(pen,'penalty_neighbors')
save(f[f.case.str.startswith('cross-')],'staffing_neighbors')
print('Matched line, local points, supplemental penalty cases:',len(line),len(ed),len(pen))
