import pandas as pd
from pathlib import Path
def read(s):return pd.read_csv('data/'+s+'.csv').set_index('case')
c,x,l=map(read,['carry','extra','local'])
m=pd.DataFrame([l.loc['steady-F1-40-35'],x.loc['condition-12-10'],x.loc['flex-11'],l.loc['steady-F2-40-35']])
m['GE']=m.xE*m.path_E_fee;m['GS']=m.revenue-m.GE;m['LE']=m.xE*m.path_E_visits_f;m['LS']=m.load_f-m.LE
assert (m.gap<=.01).all() and m.upper.iloc[1]<m.lower.iloc[0] and m.upper.iloc[2]<m.lower.iloc[3]
m[['kv','pv','pf','S','xE','X','objective','lower','upper','gap','GE','GS','LE','LS','penalty','util_f','mandatory_wait_min','mandatory_sojourn_min']].to_csv('data/four_decisions.csv',index_label='case')
t=pd.read_csv('data/transfer.csv').set_index(['source','kv'])
def fmt(v):return 'N/A' if pd.isna(v) else f'{v:.2f}'
res=[];lines=[]
for time,tag in [('steady','Stable'),('surge','Outbreak')]:
 lines.append(r'\multicolumn{10}{@{}l}{\textit{'+tag+r' period}}\\')
 for b,s in [('ref','R'),('joint','P'),('high','H')]:
  for g in ['F1','F2']:
   n=f'{b}-{time}-{g}'
   for name,v in c[c.index.str.startswith(n+'-two-') & c.index.str.endswith('-keep')].iterrows():
    a=c.loc[name.replace('-keep','-reprice')]
    j=l.loc[time+'-'+g+'-40-35'] if b=='joint' else x.loc[n+'-full']
    if n=='ref-steady-F1' and v.kv==14:j=x.loc['tie-14']
    flag=t.loc[(n+'-two',v.kv)].over_capacity
    row=dict(policy=name,over_capacity=flag)
    for key,p in [('retain',v),('reprice',a),('joint',j)]:
     row.update({key+'_'+field:p[field] for field in ('kv','S','xE','X','mandatory_wait_min','mandatory_sojourn_min','objective')})
    res.append(row)
    vals=[s+', '+g,str(int(v.kv))+('$^{*}$' if flag else '')]+[f'{p.objective:,.0f}' if p.objective>=0 else '$-'+f'{-p.objective:,.0f}'.replace(',','{,}')+'$' for p in [v,a,j]]+[fmt(z) for z in [v['S'],j['S'],v.mandatory_sojourn_min,j.mandatory_sojourn_min,v.xE]]
    lines.append(' & '.join(vals)+r'\\')
 lines.append(r'\addlinespace')

pd.DataFrame(res).to_csv('data/access_transfer.csv',index=False)
