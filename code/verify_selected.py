"""Small exact examples from Supplements A and B, separate from hospital scenarios."""
from fractions import Fraction as Q
from pathlib import Path
import json
def dot(q,c):return sum(x*y for x,y in zip(q,c))
def run():
    out={}
    c=(Q(56,19)+Q(20,19),Q(20,10))
    cols=[(1,0),(0,2),(Q(1,4),Q(3,2))]
    assert all(dot(q,c)==4 for q in cols)
    for x in [(1,5,0),(0,2,4)]:
        assert tuple(dot(q,x) for q in zip(*cols))==(1,10) and sum(x)==6
    out['A.2']=dict(loads=[1,10],entry_endpoints=[[1,5,0],[0,2,4]],X=6,V=4,H=0)
    assert 1+1/(1-Q(1,2))==3 and 2*(1+1)>3 and 9+1>3
    out['B.1.1']=dict(one_visit_virtual_rate='1/2',recurrent_virtual_rate=0,empty_cost=4,V=3)
    z,e=Q(21,100),Q(52,100)
    v,f=Q(8,5)*z+Q(6,5)*e,z+Q(3,2)*e
    cv,cf=Q(1,20)/(1-v),Q(1,100)/(1-f)
    lv=4*cv
    assert (lv,Q(8,5)*cv+cf,Q(6,5)*cv+Q(3,2)*cf)==(5,3,3)
    h=Q(-3,10)
    I=Q(1,4)**2*(1-v)**2*20+Q(2,5)**2*(1-f)**2*100
    slope=(-lv*I-h*e)/(h*h)
    assert slope==Q(23,15)
    out['B.2.2']=dict(x=['0',str(z),str(e)],load=[str(v),str(f)],I=str(I),dxE_ddeltaE=str(slope))
    rows=[]
    for r,p in [(Q(1,6),Q(1,2)),(Q(20,27),Q(1,3))]:
        l=1-2/(3-p)
        assert Q(1,11)<l<Q(2,7) and 3-2/(1-l)**2+3*r/4==0
        rows.append([r,p,Q(1,2)+3*l/4,Q(1,2)-l/4])
    assert rows[1][2]>rows[0][2] and rows[1][3]<rows[0][3]
    out['B.3.3']=[dict(zip(['r','pv','X','xE'],map(str,row))) for row in rows]
    Path('data/exact_checks.json').write_text(json.dumps(out,indent=2)+'\n')
    print('Four exact arithmetic checks passed.')
if __name__=='__main__':run()
