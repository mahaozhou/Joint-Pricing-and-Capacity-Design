from batch import *
from model.network import Network
import pandas as pd
from collections import Counter
def check():
 rows=[];specs={}
 for fn in ('models','extra','carry','local','fine','r','followup'):
  for item in json.load(open(fn+'.json')):
   specs[item['case']]=item
   m=Network(**item['model'])
   assert m.demand in ((572,30),(878,30)) and m.nu==(54,54) and m.K==18 and m.c==(112,168)
   if m.H or m.forced_e:continue
   b=st.read_record(root/'certificates'/item['stage']/(item['case']+'.json.gz'))
   w=max(b['allocations'],key=lambda z:F(z['lower']))['witness']
   x1,x2=m.fiber(tuple(map(F,w['trial_load'])))
   assert sum(x1)==sum(x2)
   rows.append(dict(case=item['case'],X=float(sum(x1)),xv_at_min_E=float(x1[0]),xf_at_min_E=float(x1[1]),xv_at_max_E=float(x2[0]),xf_at_max_E=float(x2[1]),E_min=float(x1[2]),E_max=float(x2[2]),S_min=float(sum(x2[:2])),S_max=float(sum(x1[:2])),Eshare_min=float(x1[2]/30),Eshare_max=float(x2[2]/30),Sshare_min=float(sum(x2[:2])/m.lam),Sshare_max=float(sum(x1[:2])/m.lam)))
 pd.DataFrame(rows).to_csv('data/H0.csv',index=False)
 print('H=0 records',len(rows))
 for folder in ['des','partial']:
  p=Path('sim/inputs')/folder
  data=list(csv.DictReader(open(p/'replications.csv')))
  from simulation import run_des
  for s in json.load(open(p/'design.json')):
   m=Network(**s['parameters']);assert m.demand in ((572,30),(878,30)) and m.nu==(54,54) and m.K==18
   assert [int(v['seed']) for v in data if v['case']==s['case']]==[run_des.inputs(s,i)[0] for i in range(1,201)]
 print('All DES input scales and seeds checked')
 for f,crit in [('utility_ci',3.302412763554807),('class_delay_ci',3.3280913984012046)]:
  a=pd.read_csv('sim/'+f+'.csv')
  core=a[(a.run=='partial')|a.case.str.startswith('base-new-')]
  assert core.contains.all()
  se=(a.hi95-a.lo95)/(2*1.971956544249395)
  assert ((a.avg-a.theory).abs()<=crit*se+1e-9).all()
  print(f,len(a),int(a.contains.sum()),'pointwise,',len(a),'Bonferroni')
 ops=pd.concat([pd.read_csv('sim/inputs/'+d+'/comparison.csv') for d in ('des','partial')],ignore_index=True)
 assert len(ops)==296 and int(ops.contains_reference.sum())==278
 assert ((ops['mean']-ops.reference).abs()<=3.834285512178061*ops.se+1e-9).all()
 max_all=float(ops.relative_error.max())
 max_miss=float(ops.loc[~ops.contains_reference,'relative_error'].max())
 assert abs(max_all-0.0111019701)<1e-6 and abs(max_miss-0.0079223113)<1e-6
 print(f'operational_ci {len(ops)} {int(ops.contains_reference.sum())} pointwise, {len(ops)} Bonferroni, max_rel_all={max_all:.6%}, max_rel_miss={max_miss:.6%}')
 q=pd.read_csv('data/matched.csv');assert len(q)==242 and min(q.dJ_lb)>0
 assert set(q[(q.total=='up')&(q.x_E=='down')].groupby('season').size())=={3}
if __name__=='__main__':check()
