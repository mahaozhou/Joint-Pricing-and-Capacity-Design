from batch import *
from model.queueing import g
from model.network import Network,dot
from optimization.witness import utilities
def rec(name):return st.read_record(root/'certificates/extra'/(name+'.json.gz'))
b=rec('joint-steady-F2-two')
assert st.verify(b)=='certified' and b['contending_allocations']==[[4,14]]
m=Network(**b['parameters']);a=b['optimal_envelope'];k=(4,14)
assert min(F(a[n][0]) for n in ('x_v','x_f'))>0
u,w=F(a['load_v'][1]),F(a['load_f'][1])
p=(F(b['lower_exact'])-60*u)/w
v=F(15,16)*(p+20+g(m,k,1,F(a['load_f'][0])))-g(m,k,0,u)
full=Network(**rec('joint-steady-F2-full')['parameters'])
print('two-visit lower fee bounds',float(v),float(p),'lower bound on full costs at empty pools')
for q in full.q:
 co=dot(q,[v+F(112,54),p+20+F(168,54)])
 print(float(co));assert co>150
for name,opt in [('ref-steady-F1-full',0),('followup',1)]:
 b=rec(name);m=Network(**b['parameters'])
 x=(m.lam,0,m.E) if opt==0 else (0,m.lam,m.E)
 assert dot(m.q[opt],m.phi)>dot(m.q[1-opt],m.phi)
 for kv in range(1,18):
  k=kv,18-kv
  if any(l>=n*54 for n,l in zip(k,m.load(x))):continue
  _,z=utilities(m,k,m.phi,x)
  if z[opt]>=max(0,z[1-opt]) and z[2]>=0: print(name,'exact optimum at caps',k,'utilities',list(map(float,z)))
