"""Reproduce the two-arm paired runs. Write only to the specified output folder."""
import csv,hashlib,json,subprocess,sys,time,concurrent.futures as cf
from pathlib import Path
from design import make
D=Path(__file__).resolve().parent
if str(D.parent) not in sys.path:
    sys.path.insert(0,str(D.parent))
from cpp_compile import compile_cpp
FIELDS='ns ne nv nf nE reject xv xf xE S X virtual_pct E_pct D W DE fees penalty J Jactual util_v load_v begin_v end_v max_v util_f load_f begin_f end_f max_f'.split()
HEAD=['rep','key']+[a+'_'+v for a in ['A','C'] for v in FIELDS]+['transition_'+a+'_'+b for a in ['out','v','f','E'] for b in ['out','v','f','E']]
def key(g,i):
    return int.from_bytes(hashlib.sha256(f'IISE-queue-info-20261212/{g}/{i}'.encode('ascii')).digest()[:8],'little')
def work(arg):
    policy,indices,exe=arg
    par=[len(indices),policy['warm'],policy['days']]
    for x in 'k demand price nu c routing flow mean_days U fee'.split():par.extend(policy[x])
    par.append(policy['r'])
    text=' '.join(map(str,par))+'\n'+''.join(f"{i} {key(policy['seed_group'],i)}\n" for i in indices)
    got=subprocess.run([str(exe)],input=text,text=True,check=True,capture_output=True)
    rows=list(csv.reader(got.stdout.splitlines()))
    assert len(rows)==len(indices) and all(len(x)==len(HEAD) for x in rows)
    return policy['tag'],rows
def run(dest,n=100,workers=7):
    dest.mkdir(parents=True,exist_ok=True)
    exe=dest/'queue_pair.exe'
    compile_cpp(D/'queue_pair.cpp',exe)
    policies=make(json.loads((D/'input/source.json').read_text()))
    buf={a['tag']:[] for a in policies}
    jobs=[(p,list(range(i,min(n+1,i+5))),exe) for i in range(1,n+1,5) for p in policies]
    start=time.monotonic()
    with cf.ThreadPoolExecutor(max_workers=workers) as pool:
        for j,(name,rows) in enumerate(pool.map(work,jobs),1):
            buf[name]+=rows
            if j%8==0 or j==len(jobs):print(j,len(jobs),round(time.monotonic()-start,1),flush=True)
    for name,records in buf.items():
        assert [int(r[0]) for r in records]==list(range(1,n+1))
        with (dest/(name+'.csv')).open('w',newline='',encoding='utf-8') as f:
            w=csv.writer(f);w.writerow(HEAD);w.writerows(records)
    exe.unlink()
if __name__=='__main__':
    run(Path(sys.argv[1]) if len(sys.argv)>1 else D/'rerun',int(sys.argv[2]) if len(sys.argv)>2 else 100,int(sys.argv[3]) if len(sys.argv)>3 else 7)
