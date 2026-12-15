"""Sanity tests on the saved inputs, paired results and live queue rule."""
from pathlib import Path
import csv,sys,json,statistics as stats
from analyze import calc,read
from design import make
D=Path(__file__).resolve().parent
data=json.loads((D/'input/source.json').read_text())
ps=make(data)
def u(p,i,n):
    j=int(i>0)
    mu=p['nu'][j];k=p['k'][j]
    soj=1/mu+max(0,n-k+1)/(mu*k)
    return p['U'][i]+p['c'][j]*(p['mean_days'][j]-soj)
def checks(loc):
    summary,contrast,checks,model=calc(loc)
    assert len(summary)==72 and len(contrast)==54 and len(model)==35
    assert all(x['replications']==200 for x in checks)
    rr=[read(loc/(p['tag']+'.csv')) for p in ps]
    for p,rows in zip(ps,rr):
        for j in [0,1,2]:
            k=p['k'][int(j>0)]
            assert u(p,j,k-1)>u(p,j,k)
            assert abs(u(p,j,0)-u(p,j,k-1))<1e-9
        assert len({x['key'] for x in rows})==200
    assert len({r['key'] for case in rr for r in case})==400
    assert u(ps[-1],2,24)>0 and u(ps[-1],2,25)<0
    assert all(a['A_nE']=='0' and not a['A_DE'] for a in rr[-1])
    assert all(r1['A_ns']==r2['A_ns']==r3['A_ns'] and r1['A_ne']==r2['A_ne']==r3['A_ne'] for r1,r2,r3 in zip(*rr[:3]))
    # All strategic arrivals in the F1 samples participate. Billing differences
    # under expected path charges depend only on their change of initial channel.
    for p,records in zip(ps,rr):
        for r in records:
            subj=sum((float(r['C_x'+t])-float(r['A_x'+t]))*(p['fee'][i]+p['r']) for i,t in enumerate('vfE'))
            assert abs(subj-(float(r['C_J'])-float(r['A_J'])))<1e-7
    for p,records in zip(ps[:2],rr[:2]):
        for r in records:
            if r['C_reject']=='0':
                implied=float(r['C_xf'])*(p['fee'][1]-p['fee'][0])
                assert abs(implied-(float(r['C_J'])-float(r['A_J'])))<1e-7
    print('Verified 4 x 200 paired outcomes, demand and billing identities, empty E baseline and first-visit thresholds.')
    print('A-arm model comparisons inside pointwise intervals:',sum(x['contains'] for x in model),'of',len(model))
    x=rr[-1]
    n=sum(int(r['C_nE']) for r in x)
    print('Outbreak E entrants / E potential, 4000000 observation days:',n,sum(int(r['C_ne']) for r in x))
    if n:print('Outbreak E mean per replication and pooled patient mean:',stats.mean(float(r['C_DE']) for r in x),sum(int(r['C_nE'])*float(r['C_DE']) for r in x)/n)
if __name__=='__main__':checks(Path(sys.argv[1]) if len(sys.argv)>1 else D/'results')
