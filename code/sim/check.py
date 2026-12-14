"""Run with Python 3.9+ from any directory. No simulation or external packages required."""
import csv, json, math, statistics
from fractions import Fraction as Q
from pathlib import Path
from collections import defaultdict
D=Path(__file__).resolve().parent
def read(p):
    with p.open(encoding='utf-8-sig',newline='') as f: return list(csv.DictReader(f))
def write(name, rows):
    with (D/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def ci(a):
    assert len(a)==30
    m=statistics.mean(a)
    rad=2.045229642132703*statistics.stdev(a)/math.sqrt(30)  # t(29), quantile .975
    return m,m-rad,m+rad
def paths(p):
    av,d1,d2,af,de,ae=map(Q,p['routing'])
    det=(1-av)*(1-af)-d1*d2
    assert det>0
    v=((1-af)/det,d1/det);f=(d2/det,(1-av)/det)
    E=(de*v[0]+ae*f[0],1+de*v[1]+ae*f[1])
    return [[float(a),float(b)] for a,b in (v,f,E)]
def checks(e):
    # For each route, comparison to zero and the alternative route if available
    if e['entrance']=='mixed':
        req=['=0' if e['side_S']=='partial' else '>0']*2+['=0']
    elif e['entrance']=='online':
        req=['=0' if e['side_S']=='partial' else '>0','n/a','>0']
    elif e['entrance']=='offline':req=['n/a','=0' if e['side_S']=='partial' else '>0','<0']
    else: raise ValueError('unseen support')
    return req[:2]+[{'zero':'<0','partial':'=0','full':'>0'}[e['side_E']],req[2]]
def result(lo,hi,cond):
    if cond=='n/a': return 'n/a'
    if cond=='=0': return 'compatible' if lo<=0<=hi else 'check'
    if (cond=='>0' and lo>0) or (cond=='<0' and hi<0):return 'supported'
    return 'unresolved' if lo<=0<=hi else 'check'
out=[];rep=[];delays=[]
ids=['Uv','Uf','UE','Uv-Uf']
for run in ['des','des_extension_3','partial']:
    loc=D/'inputs'/run
    designs=json.loads((loc/'design.json').read_text())
    rr=read(loc/'replications.csv')
    compare={(r['case'],r['metric']):r for r in read(loc/'comparison.csv')}
    assert len(rr)==len(designs)*30
    for spec in designs:
        name=spec['case'];p=spec['parameters'];m=spec['metrics']
        q=paths(p); v=float(Q(p['V']));tv,tf=map(float,map(Q,p['c']));T=float(Q(p['T']))
        def u(wv,wf):
            C=(m['pv']+tv*wv/480,m['pf']+T+tf*wf/480)
            a=[v-i*C[0]-j*C[1] for i,j in q]
            return a+[a[0]-a[1]]
        ref=u(m['sojourn_v_min'],m['sojourn_f_min'])
        for i,x in enumerate('vfE'): 
            assert abs(ref[i]-m['path_'+x+'_utility'])<1e-7
        cases=[r for r in rr if r['case']==name]
        assert len(set(r['seed'] for r in cases))==30
        vals=[]
        for r in cases:
            a=u(float(r['sojourn_min_v']),float(r['sojourn_min_f']))
            vals.append(a)
            rep.append(dict(run=run,case=name,rep=r['replication'],seed=r['seed'],**dict(zip(ids,a))))
        cond=checks(m)
        for i,c in enumerate(ids):
            avg,lo,hi=ci([a[i] for a in vals])
            out.append(dict(run=run,case=name,variable=c,theory=ref[i],avg=avg,lo95=lo,hi95=hi,contains=lo<=ref[i]<=hi,comparison_to_zero=cond[i],result=result(lo,hi,cond[i]),entrance=m['entrance'],S=m['side_S'],E=m['side_E']))
        for x in 'vfE':
            if not m['x'+x]>1e-8:continue
            for measure in ['wait_min','sojourn_min']:
                k=x+'_'+measure
                avg,lo,hi=ci([float(r[k]) for r in cases])
                old=compare[(name,k)]
                assert abs(float(old['low95'])-lo)<1e-7 and abs(float(old['high95'])-hi)<1e-7
                val=float(old['reference'])
                delays.append(dict(run=run,case=name,path=x,metric=measure,theory=val,avg=avg,lo95=lo,hi95=hi,contains=lo<=val<=hi))
assert len(rep)==360 and len(out)==48
for d in ['des','des_extension_3','partial']:
    for record in [out,delays]:
        sel=[r for r in record if r['run']==d]
        print(d,len(sel),sum(r['contains'] for r in sel))
print('conditions', {a:sum(i['result']==a for i in out) for a in set(i['result'] for i in out)})
write('utility_by_rep.csv',rep);write('utility_ci.csv',out);write('class_delay_ci.csv',delays)
