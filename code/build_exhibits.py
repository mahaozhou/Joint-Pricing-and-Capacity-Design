"""Create per-exhibit CSVs from the recomputed outputs in a private work directory."""
import pandas as pd, json, gzip, csv
from pathlib import Path
from fractions import Fraction as F
out=Path('../exhibits')
def read(k):return pd.read_csv('data/'+k+'.csv')
def put(n,d,length=None):
    if length is not None:assert len(d)==length,(n,len(d),length)
    f=out/('plot_data' if n.startswith('figure') else 'tables')/(n+'.csv')
    f.parent.mkdir(parents=True,exist_ok=True)
    d.to_csv(f,index=False,encoding='utf-8-sig')
def table(n,d,length=None):put('table_'+n,d,length)
def fig(n,d,length=None):put('figure_'+n,d,length)
b=read('base').query("group=='base_new'").copy()
ex=read('extra')
def cols(d,fields):return d[fields.split()].copy()
table('1',cols(b,'case season regime lam lamE K nu_v nu_f av d1 d2 af de ae V T cv cf r price'),6)
b=pd.concat([b,ex[ex.case=='tie-14'].assign(season='steady',regime='F1')]).sort_values(['season','regime','kv'])
table('2',cols(b,'case season regime kv kf pv pf xv xE X objective all_sojourn_min mandatory_sojourn_min lower upper'),7)
grad=read('gradient')
rows=[]
for a,d in grad.groupby('d1'):
    u=d.set_index('mode')
    rows.append(dict(d1=a,d2=u.d2.iloc[0],kv=u.loc['predict','kv'],predicted_X=u.loc['predict','X'],retain_X=u.loc['retain','X'],**{i+'_J':u.loc[i,'objective'] for i in ('retain','reprice','joint')}))
table('3',pd.DataFrame(rows),6)
t4=read('four_decisions');t4.insert(1,'regime',['F1','F1','F2','F2']);table('4',t4,4)
table('C1',read('access_transfer'),14)
table('C2',grad[grad.d1.between(.20,.35)&(grad['mode']!='predict')],12)
diag=read('diagnostics')
table('C3',cols(diag[diag.case.str.startswith('P-')],'case lamE kv pv pf S xE resid_v resid_f G_S G_E optimized objective lower upper'),12)
d1=diag[diag.case.str.match('[OZR]-F[012]-F')].copy()
d1['regime']=d1.case.str.split('-').str[1];d1['d2']=d1.case.str.startswith('R').astype(float)*.10;d1['de']=(~d1.case.str.startswith('O')).astype(float)*.05
table('D1',cols(d1.sort_values(['d2','de','regime']),'case d2 de regime kv objective lower upper'),9)
grid=read('grid_refined')
paired=read('matched')
a=paired.query("season=='steady' & total=='up' & x_E=='down'")
d=grid[grid.case.isin(list(a.A)+list(a.B))]
table('D2',cols(d,'case d1 d2 regime kv total_lo total_hi x_E_lo x_E_hi'),6)
line=read('line_040')
table('D3',line[line.d2.isin([.263,.264,.284,.285,.367,.368])],6)
d4_cols='case regime d1 d2 kv pv pf X xE objective lower upper'
d4=cols(read('staffing_neighbors'),d4_cols)
nf2=cols(grid[grid.case=='narrow-F2'],d4_cols)
assert len(nf2)==1
idx=d4.index[d4.case=='cross-500-400-F2-11']
assert len(idx)==1
for col in d4.columns:
    d4.loc[idx,col]=nf2[col].iloc[0]
table('D4',d4,8)
price=cols(ex[ex.case.str.startswith('price-')],'case de ae d1 d2 kv pv pf xv xf S xE X load_v load_f')
table('D5',price,4)
r=read('r').query('lam==572 & d1==.4 & d2==.35')
table('D6',cols(r[r.r.isin([12,16,40])],'case regime r kv pv pf X xE revenue objective'),6)
delays=pd.read_csv('sim/class_delay_ci.csv')
table('E1',delays[delays.run=='partial'],8)
u=pd.read_csv('sim/utility_ci.csv')
table('E2',u[(u.run=='des')&u.case.str.startswith('base-new-')],24)
q=pd.read_csv('queue/results/paired.csv')
# Both panels of Table F.1 use the same four policies. The second
# panel reports current minus mean entry and objective, with paired CIs.
metrics = ['virtual_pct','D','DE','X','J']
f1 = q[q.metric.isin(metrics)].copy()
assert set(f1['case']) == {'S13','S14','S02','O02'}
assert not f1.duplicated(['case','metric']).any()
table('F1',f1,20)
s=cols(read('one_factor'),'case season regime d1 d2 kv xv X xE')
fig('2',s.query("season=='steady' & regime!='F0'"),42)
fig('D1',s,126)
g=price.set_index('case')
fig('3',pd.DataFrame([dict(case=t,**{'delta_'+v:g.loc['price-'+t+'-55',v]-g.loc['price-'+t+'-60',v] for v in ['S','xE','X']}) for t in 'AB']),2)
fig('4',cols(r[(r.r%4==0)|r.r.isin([13.77,13.78])],'case regime r kv pv pf X xE'),24)
sw=pd.concat([read('local'),read('fine')])
fig('D2',cols(sw[sw.case.str.match(r'(switch-|narrow-)[0-9]')].sort_values('d2'),'case regime d1 d2 kv pf X xv'),32)
fig('D3',paired,242)
with open('data/staff_bounds.csv','w',newline='') as f:
    w=csv.writer(f);w.writerow(['stage','case','kv','kf','lower','upper','contender','certificate'])
    for p in sorted(Path('certificates').glob('*/*.json.gz')):
        with gzip.open(p) as z:b=json.load(z)
        for item in b['allocations']:
            w.writerow([p.parent.name,b['case'],*item['k'],float(F(item['lower'])),float(F(item['upper'])),int(item['k'] in b['contending_allocations']),p.as_posix()])
print('16 table datasets and 6 figure datasets ready.')
