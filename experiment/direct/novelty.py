"""Exploratory robustness check. Never used to select the edit."""
from direct.analysis import *
import pyarrow.parquet as pq
def grams(s,n):
 w=re.findall(r'\w+',s.casefold())
 return set(zip(*(w[i:] for i in range(n))))
def check():
 rows=pq.read_table('data/train.parquet',columns=['eng','wes']).to_pylist()
 def allgrams(key,n):return set().union(*(grams(r[key],n) for r in rows))
 seen=allgrams('eng',4)
 data={k:read('direct/'+k+'-test') for k in ('base','instructed','structural','shuffled','final')}
 data['copy']=replace(data['base'],[r['src'] for r in data['base']])
 groups={'no_shared_source_4gram':[],'shared_source_4gram':[]}
 for i,r in enumerate(data['final']):
  groups[('' if grams(r['src'],4)&seen else 'no_')+'shared_source_4gram'].append(i)
 results={}
 for k,ix in groups.items():
  if ix:results[k]=dict(n=len(ix),models={label:measure([v[i] for i in ix]) for label,v in data.items()})
 def norm(x):return re.sub(r'[\W_]+','',x.casefold())
 strings={norm(v) for row in rows for v in row.values()}
 assert not any(norm(r[k]) in strings for r in data['final'] for k in ['src','a'])
 results['exact_overlaps']=0
 for k,v in data.items():
  print(k,'empty',sum(not r['pred'].strip() for r in v),'beats copy',sum(r['chrf']>c['chrf'] for r,c in zip(v,data['copy'])))
 write('direct/robustness',results)
if __name__=='__main__':check()
