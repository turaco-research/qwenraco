import pyarrow.parquet as pq,random,re,json,hashlib
from pathlib import Path
def key(s):return re.sub(r'[\W_]+','',s.casefold())
def records(part):return pq.read_table('data/'+part+'.parquet',columns=['eng','wes']).to_pylist()
def save(name,rows):
 p=Path('direct/'+name+'.json')
 p.write_text(json.dumps(rows,ensure_ascii=False,indent=1))
 print(name,len(rows),hashlib.sha256(p.read_bytes()).hexdigest())
seen={key(v) for r in records('train') for v in r.values()}
for p in ['data/test','data/dev','translation/test','translation/validation']:
 for r in json.load(open(p+'.json')):seen.update(key(r.get(k,'')) for k in ['a','src','q'])
for part,n in [('validation',48),('test',192)]:
 rows=records(part)
 random.Random(90137).shuffle(rows)
 out=[]
 for r in rows:
  x,y=r.values()
  keys={key(x),key(y)}
  if len(keys)<2 or keys&seen or not (4<=len(x.split())<=22 and 3<=len(y.split())<=30):continue
  out.append(dict(src=x,a=y,task='to_wes',q=x))
  seen.update(keys)
  if len(out)==n:break
 assert len(out)==n
 save(part,out)
