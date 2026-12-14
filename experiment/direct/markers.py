"""Exploratory token diagnostics. Statistics are never fed back to the model."""
from mt_metrics import *
import pyarrow.parquet as pq
def counts(rows,key):
 c=Counter()
 for r in rows:c.update(words(r[key]))
 return c
train=pq.read_table('data/train.parquet',columns=['eng','wes']).to_pylist()
e,w=counts(train,'eng'),counts(train,'wes')
# Target-enriched word types defined entirely from train.
markers={s for s,n in w.items() if n>=100 and n>=10*(1+e[s])}
def digits(s):return Counter(re.findall(r'\d+',s))
report={}
for k in ('base','instructed','structural','shuffled','final'):
 rows=read('direct/'+k+'-test')
 gold=Counter()
 out=Counter()
 hit=Counter()
 for r in rows:
  a=words(r['a'])-words(r['src'])
  b=words(r['pred'])-words(r['src'])
  gold.update(a)
  out.update(b)
  hit.update(a&b)
 def n(c):return sum(c[m] for m in markers)
 report[k]=dict(ref=n(gold),output=n(out),matched=n(hit),micro=f1(n(hit),n(out),n(gold)),added_digits=sum(bool(digits(r['pred'])-digits(r['src'])) for r in rows),top=sorted([(hit[m],m,out[m],gold[m]) for m in markers],reverse=True)[:15])
write('direct/markers',report)
