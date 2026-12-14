from extend import *
def refine():
 jobs=[]
 for b in [261,262,263,264,281,282,283,284,366,367,368,369]:
  for g in ('F1','F2'):
   m=setting(('.15','.4',F(b,1000),'.15','.05','.25'),(572,30),g,r=10)
   jobs.append(dict(case=f'line-{b}-{g}',model=m.record(),fixed_kv=None,regime=g,season='steady',epsilon='.001',stage='followup',source='local'))
 for r in [21,22,23]:
  m=setting(('.15','.4','.30','.15','.05','.25'),(572,30),'F1',r=r)
  jobs.append(dict(case=f'pen-400-300-F1-{r}',model=m.record(),fixed_kv=None,regime='F1',season='steady',epsilon='.001',stage='followup',source='local'))
 for j in design():
  if j['case'].startswith(('edge-490-','edge-500-')):jobs.append(dict(j,case='tight-'+j['case'],epsilon='.0001',source='local'))
 return jobs
if __name__=='__main__':
 jobs=refine()
 json.dump(jobs,open('refined.json','w'),indent=1)
 compute(jobs)
