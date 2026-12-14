"""Run one policy replication in each C++ simulator and one price/flow certificate check."""
from batch import *
from cpp_compile import compile_cpp
import tempfile,subprocess,importlib.util,math
from simulation import run_des as des
def main():
    assert replay(json.load(open('models.json'))[0])[1]=='certified'
    sys.path.insert(0,str(root/'queue'))
    spec=importlib.util.spec_from_file_location('paired',root/'queue/run.py')
    pair=importlib.util.module_from_spec(spec);spec.loader.exec_module(pair)
    with tempfile.TemporaryDirectory() as tmp:
        t=Path(tmp)
        for nm,src in [('des','engine/simulation/network_des.cpp'),('pair','queue/queue_pair.cpp')]:
            compile_cpp(root/src,t/(nm+'.exe'))
        ds=root/'sim/inputs/des'
        s=json.loads((ds/'design.json').read_text())[0]
        des.DIR=t;(t/'replications').mkdir()
        des.run((s,1,t/'des.exe'))
        rows=list(csv.DictReader(open(ds/'replications.csv',encoding='utf-8-sig')))
        row=next(x for x in rows if x['case']==s['case'])
        seed=des.inputs(s,1)[0]
        assert int(row['seed'])==seed and next((t/'replications').glob('*.csv')).read_text().startswith(str(seed)+',')
        po=pair.make(json.loads((root/'queue/input/source.json').read_text()))[0]
        tag,samples=pair.work((po,[1],t/'pair.exe'))
        out=dict(zip(pair.HEAD,samples[0]))
        assert int(out['key'])==pair.key(po['seed_group'],1)
        assert float(out['A_X'])>0 and float(out['C_X'])>0
        print('Checked the solver certificate and both seeded simulation entry points.',s['case'],tag)
if __name__=='__main__':main()
