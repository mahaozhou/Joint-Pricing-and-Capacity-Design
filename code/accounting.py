from run import *
from experiments.metrics import evidence
import pandas as pd
rows=[]
for j in jobs():
 b=st.read_record(root/'certificates/diagnostics'/(j['case']+'.json.gz'))
 assert b['parameters']==j['model'] and b['replay']=='certified' and F(b['gap_exact'])<=F('.01')
 m=st.Network(**b['parameters']);e=evidence(b)
 ge=e['xE']*e['path_E_fee'];gs=e['revenue']-ge
 rs=10*(572-e['S']);re=10*(float(m.E)-e['xE'])
 obj=gs-rs+(ge if m.ledger=='full' else 0)-(re if m.ledger!='W' else 0)
 offset=300 if m.ledger=='W' else 0
 lo=b['lower']+offset;hi=b['upper']+offset
 assert abs(obj-lo)<.011, (j['case'],obj,lo)
 rows.append(dict(case=j['case'],lamE=float(m.E),G_S=gs,G_E=ge,pen_S=rs,pen_E=re,optimized=obj,lower=lo,upper=hi,gap=b['gap'],E_v=e['path_E_visits_v']*e['xE'],E_f=e['path_E_visits_f']*e['xE'],resid_v=e['cap_v']-e['path_E_visits_v']*e['xE'],resid_f=e['cap_f']-e['path_E_visits_f']*e['xE'],**{k:v for k,v in e.items() if not k.startswith('vi_') and k!='all_optima_enclosure'}))
d=pd.DataFrame(rows);d.to_csv('data/diagnostics.csv',index=False)
print(d[['case','kv','pv','pf','S','xE','E_v','E_f','G_E','optimized','objective','contending_allocations']].round(2).to_string(index=False))
