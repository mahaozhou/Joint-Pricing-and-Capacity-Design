"""Create or check the four frozen policies. The experiment ships with its extracted inputs."""
import csv, math, json, sys
from pathlib import Path
from fractions import Fraction as F
D=Path(__file__).resolve().parent
def from_stage4(stage):
    source=stage/'results'
    specs=json.loads((source/'des/design.json').read_text())
    selected=[x for x in specs if x['case'] in ('base-new-steady-F1','base-new-steady-F2','base-new-surge-F2')]
    assert len(selected)==3
    with (source/'tables'/'fixed_workload.csv').open(encoding='utf-8-sig') as f:
        ties=[r for r in csv.DictReader(f) if r['case']=='new_steady_cap_rank0' and r['regime']=='F1' and r['opt']=='True']
    assert {r['kv'] for r in ties}=={'13','14'}
    return dict(designs=selected,ties=ties)
def wait(w,k,nu):
    a=w/nu
    assert 0 <= a < k
    b=a**k/math.factorial(k)*k/(k-a)
    pw=b/(sum(a**i/math.factorial(i) for i in range(k))+b)
    return 1/nu+pw/(k*nu-w)
def make(data):
    out=[]
    for s in data['designs']:
        p=s['parameters']; m=s['metrics']
        av,d1,d2,af,de,ae=[F(x) for x in p['routing']]
        delta=(1-av)*(1-af)-d1*d2
        assert delta>0 and all(0<=x<=1 for x in [av+d1,af+d2,de+ae])
        v=[(1-af)/delta,d1/delta]; f=[d2/delta,(1-av)/delta]
        E=[de*v[0]+ae*f[0],1+de*v[1]+ae*f[1]]
        Q=[[float(y) for y in q] for q in [v,f,E]]
        flow=[m[k] for k in ['xv','xf','xE']]
        loads=[sum(x*q[j] for x,q in zip(flow,Q)) for j in range(2)]
        demand=[float(F(a)) for a in p['demand']]
        c=[float(F(a)) for a in p['c']]
        nu=[float(F(a)) for a in p['nu']]
        v0,T,r=[float(F(p[k])) for k in ['V','T','r']]
        names={'base-new-steady-F1':[('S13',13),('S14',14)],'base-new-steady-F2':[('S02',2)],'base-new-surge-F2':[('O02',2)]}
        for tag,k in names[s['case']]:
            K=[k,p['K']-k];price=[m['pv'],m['pf']]
            W=[wait(y,z,u) for y,z,u in zip(loads,K,nu)]
            U=[v0-sum(q[j]*(price[j]+c[j]*W[j]+T*j) for j in (0,1)) for q in Q]
            fee=[sum(q[j]*price[j] for j in (0,1)) for q in Q]
            soj=[sum(q[j]*W[j] for j in (0,1))*480 for q in Q]
            best=max(0.,*U[:2])
            if sum(flow[:2])<demand[0]-1e-7:assert best<1e-7
            for j in (0,1):
                if flow[j]>0:assert abs(U[j]-best)<1e-7
                assert abs(loads[j]-m['load_'+'vf'[j]])<1e-7
            if flow[2]>0:assert U[2]>-1e-7
            if flow[2]<demand[1]:assert U[2]<1e-7
            if tag in ('S13','S14'):
                t=next(x for x in data['ties'] if int(x['kv'])==k)
                for j in range(2):
                    assert abs(float(t['generalized_'+'vf'[j]])-price[j]-c[j]*W[j]-T*j)<1e-7
            if k==m['kv']:
                assert max(abs(y-m['path_'+i+'_utility']) for i,y in zip('vfE',U))<1e-7
            J=sum(a*b for a,b in zip(fee,flow))-r*(sum(demand)-sum(flow))
            assert abs(J-m['objective'])<1e-6
            out.append(dict(tag=tag,origin=s['case'],warm=2500,days=20000,pairs=200,seed_group=1 if tag.startswith('S') else 2,
                     demand=demand,nu=nu,c=c,price=price,k=K,V=v0,T=T,r=r,routing=[float(z) for z in [av,d1,d2,af,de,ae]],Q=Q,
                     flow=flow,load=loads,mean_days=W,U=U,fee=fee,J=J,times=soj))
    assert [x['tag'] for x in out]==['S13','S14','S02','O02']
    return out
if __name__=='__main__':
    if len(sys.argv)>1:
        obj=from_stage4(Path(sys.argv[1]))
        (D/'input/source.json').write_text(json.dumps(obj,indent=2))
    policies=make(json.loads((D/'input/source.json').read_text()))
    (D/'input/policies.json').write_text(json.dumps(policies,indent=2))
    for a in policies:print(a['tag'],a['k'],a['price'],a['flow'],a['U'],a['times'],a['J'])
