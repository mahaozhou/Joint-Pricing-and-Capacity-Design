"""Within-pair differences and across-allocation contrasts. Python standard library only."""
import sys,csv,math,statistics as st,json
from pathlib import Path
from design import make
from run import key,HEAD
BASE=Path(__file__).resolve().parent
MET='xv xf xE S X virtual_pct E_pct D W DE fees penalty J Jactual util_v util_f load_v load_f'.split()
def read(file):
    with file.open(encoding='utf-8-sig',newline='') as f:
        r=csv.DictReader(f);assert r.fieldnames==HEAD;return list(r)
def write(file,records):
    with file.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
def stat(x):
    if not x:return (None,)*4
    if len(x)!=200:raise ValueError('This CI is for 200 pairs with complete outcomes')
    m=st.mean(x);se=st.stdev(x)/math.sqrt(200);h=1.971956544249395*se # t .975, df=199
    return m,se,m-h,m+h
def asarr(rr,k):
    return [float(b[k]) if b[k] else None for b in rr]
def compare(ident,met,a,b):
    diff=[y-x for x,y in zip(a,b) if x is not None and y is not None]
    a=[x for x in a if x is not None];b=[x for x in b if x is not None]
    x=stat(a);y=stat(b);d=stat(diff)
    return dict(case=ident,metric=met,n_A=len(a),A=x[0],A_low=x[2],A_high=x[3],n_C=len(b),C=y[0],C_low=y[2],C_high=y[3],pairs=len(diff),difference=d[0],SE=d[1],low=d[2],high=d[3])
def close(x,y): assert abs(x-y)<1e-7,(x,y)
def audit(p,rr):
    d=p['days'];assert len(rr)==p['pairs']
    for i,row in enumerate(rr,1):
        assert int(row['rep'])==i and int(row['key'])==key(p['seed_group'],i)
        assert row['A_ns']==row['C_ns'] and row['A_ne']==row['C_ne']
        for a in 'AC':
            def r(k):return float(row[a+'_'+k])
            close(r('ns')+r('ne'),r('nv')+r('nf')+r('nE')+r('reject'))
            close(r('nv')+r('nf')+r('nE'),r('X')*d)
            assert r('nE')<=r('ne') and r('nv')+r('nf')<=r('ns')
            close(r('virtual_pct'),100*r('nv')/(r('nf')+r('nv')))
            close(r('E_pct'),100*r('nE')/r('ne'))
            close(r('J'),sum(r('n'+s)*v/d for s,v in zip('vfE',p['fee']))-r('reject')*p['r']/d)
            assert (not row[a+'_DE'])==(r('nE')==0) and r('D')>=r('W')
            for j in 'vf':
                assert 0<=r('util_'+j)<=1+1e-12  # floating point summation of busy intervals
            for t in ['v','f','E','out']:
                cnt=sum(int(row['transition_'+(t+'_'+u if a=='A' else u+'_'+t)]) for u in ['v','f','E','out'])
                assert cnt==r('reject' if t=='out' else 'n'+t)
            assert not any(int(row['transition_'+x]) for x in ('v_E','f_E','E_v','E_f'))
    return {'case':p['tag'],'replications':len(rr),'arrivals':sum(int(r['A_ne'])+int(r['A_ns']) for r in rr),
         'A_E_total':sum(int(r['A_nE']) for r in rr),'C_E_total':sum(int(r['C_nE']) for r in rr),
         'C_min_E_count':min(int(r['C_nE']) for r in rr),
         'A_rejections':sum(int(r['A_reject']) for r in rr),'C_rejections':sum(int(r['C_reject']) for r in rr),
         'max_C_v':max(int(r['C_max_v']) for r in rr),'max_C_f':max(int(r['C_max_f']) for r in rr)}
def calc(loc):
    ps=make(json.loads((BASE/'input/source.json').read_text()))
    groups={};summary=[];checks=[];model=[];contrast=[]
    for p in ps:
        tag=p['tag'];rr=read(loc/(tag+'.csv'));groups[tag]=rr
        checks.append(audit(p,rr))
        q=p['flow'];X=sum(q);v,f,e=q
        target=dict(xv=v,xf=f,xE=e,X=X,S=v+f,virtual_pct=100*v/(v+f),D=sum(a*b for a,b in zip(q,p['times']))/X,DE=p['times'][2] if e else None,J=p['J'])
        for m in MET:
            a=asarr(rr,'A_'+m);b=asarr(rr,'C_'+m)
            s=compare(tag,m,a,b);summary.append(s)
            if m in target and target[m]!=None:
                model.append(dict(case=tag,metric=m,model=target[m],mean=s['A'],low=s['A_low'],high=s['A_high'],contains=s['A_low']-1e-8<=target[m]<=s['A_high']+1e-8))
    for x,y in zip(groups['S13'],groups['S14']):
        assert x['key']==y['key'] and all(x[k]==y[k] for k in ['A_ns','A_ne','A_nv','A_nf','A_nE','A_J'])
    for m in MET:
        for arm in ('A','C','D'):
            def series(g):
                if arm!='D':return asarr(g,arm+'_'+m)
                return [float(r['C_'+m])-float(r['A_'+m]) for r in g]
            row=compare(arm,m,series(groups['S13']),series(groups['S14']))
            contrast.append(dict(arm=arm,metric=m,mean13=row['A'],mean14=row['C'],diff14minus13=row['difference'],low=row['low'],high=row['high']))
    write(loc/'paired.csv',summary);write(loc/'tie_contrast.csv',contrast);write(loc/'baseline_check.csv',model)
    (loc/'checks.json').write_text(json.dumps(checks,indent=2))
    return summary,contrast,checks,model
if __name__=='__main__':
    summary,contr,checks,model=calc(Path(sys.argv[1]) if len(sys.argv)>1 else BASE/'results')
    for r in summary:
        if r['metric'] in 'xv xE X virtual_pct E_pct D DE fees penalty J Jactual'.split():
            print(r['case'],r['metric'],*[round(r[k],5) if r[k]!=None else 'N/A' for k in ('A','C','difference','low','high')])
    for r in contr:
        if r['metric'] in ('DE','J','D','Jactual'): print(r)
    print(checks)
    print('baseline exceptions', [r for r in model if not r['contains']])
