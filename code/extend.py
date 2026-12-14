"""Section 6 additional comparisons. Preserve the inputs of the first revision."""
from batch import *
from dataclasses import replace
def design():
 todo=[]
 def add(name,d1,d2,reg='F2',r=10,k=None,visits=None,eps='.01'):
  m=setting(('.15',F(d1,1000),F(d2,1000),'.15','.05','.25'),(572,30),reg,r=r,visits=visits)
  todo.append(dict(case=name,model=m.record(),fixed_kv=k,regime=reg,season='steady',epsilon=eps,stage='followup',source='new'))
 for a in [200,250,300,350]:
  add(f'two-{a}',a,a-50,visits=2)
  add(f'full-{a}',a,a-50)
 for a,b in [(400,300),(500,400)]:
  for g in ('F1','F2'):
   for k in [11,12]:
    add(f'cross-{a}-{b}-{g}-{k}',a,b,g,k=k,eps='.001')
   for r in range(4,40,4):
    add(f'pen-{a}-{b}-{g}-{r}',a,b,g,r)
 for a,b in [(390,300),(410,300),(390,350),(410,350),(490,400),(500,390),(500,410)]:
  for g in ('F1','F2'): add(f'edge-{a}-{b}-{g}',a,b,g)
 for b in sorted(set(range(25,500,50))|set(range(255,400,5))|{100,125,135,140,145,155,160,165,175,185,190,195,205,210,215,225,235,240,245}):
  if b%50==0 and b!=100:continue
  for g in ('F1','F2'):add(f'line-{b}-{g}',400,b,g)
 return todo
def follow():
 todo=[]
 for job in design():
  if not job['case'].startswith('two-'): continue
  b=st.read_record(root/'certificates/followup'/(job['case']+'.json.gz'))
  assert b['replay']=='certified'
  for k in b['contending_allocations']:
   a=b['allocations'][k[0]-1]
   assert a['witness'] and F(b['lower_exact'])-F(a['lower'])<=F('.01')
   m=replace(st.Network(**job['model']),visits=None)
   p=a['witness']['price']
   for typ,mod in [('keep',replace(m,price=tuple((z,z) for z in p))),('reprice',m)]:
    todo.append(dict(case=job['case']+f'-{k[0]}-{typ}',model=mod.record(),fixed_kv=k[0],regime='F2',season='steady',epsilon='.01',stage='followup',source=job['case']))
 return todo
def path(j):return root/'certificates/followup'/(j['case']+'.json.gz')
def compute(jobs):
 with ProcessPoolExecutor(int(os.environ.get('WORKERS','7'))) as pool:
  for f in as_completed([pool.submit(work,j) for j in jobs if not path(j).exists() or st.read_record(path(j))['replay']!='certified']):
   print(*f.result(),flush=True)
if __name__=='__main__':
 a=design()
 compute(a[:8])
 b=follow()
 add=json.load(open('refined.json')) if Path('refined.json').exists() else []
 json.dump(a+b+add,open('followup.json','w'),indent=1)
 compute(b+a[8:]+add)
