from mt_metrics import *
from sacrebleu.metrics import CHRF
import numpy as np,csv,sys
ch=CHRF()
def measure(rows):
 return dict(chrf=statistics.mean(r['chrf'] for r in rows),corpus=ch.corpus_score([r['pred'] for r in rows],[[r['a'] for r in rows]]).score,cap=sum(r['cap'] for r in rows),copies=sum(r['copy'] for r in rows),**rates(rows))
def replace(rows,preds):
 return [dict(r,pred=p,copy=int(r['src']==p),cap=0,chrf=ch.sentence_score(p,[r['a']]).score) for r,p in zip(rows,preds)]
def main(split):
 data={p.name.split('-'+split)[0]:json.loads(p.read_text()) for p in sorted(Path('direct').glob('*-'+split+'.json')) if not p.name.startswith('.')}
 base=data['base']
 data['copy']=replace(base,[r['src'] for r in base])
 data['first-line']=replace(base,[r['pred'].split('\n')[0] for r in base])
 report={k:measure(v) for k,v in data.items()}
 print('model  chrF corpus cap copies new-F1')
 for k,d in report.items():print(k,*[round(d[x],2) for x in ('chrf','corpus','cap','copies','micro')])
 if split=='test':
  final=data['final']
  rng=np.random.default_rng(413)
  idx=rng.integers(len(base),size=(10000,len(base)))
  def stats(rows):
   a=np.array([[r['chrf'],*novelty(r)] for r in rows])
   avg,n,p,r=a[idx].mean(axis=1).T
   return np.array([avg,200*n/np.maximum(p+r,1.e-10)])
  ci={}
  for k,v in data.items():
   assert [(r['src'],r['a']) for r in v]==[(r['src'],r['a']) for r in base]
   diff=stats(final)-stats(v)
   ci[k]=np.percentile(diff,[2.5,97.5],axis=1).T.tolist()
  print(ci)
  report['intervals']=ci
  with open('direct/comparison.csv','w') as f:
   w=csv.writer(f)
   w.writerow(['English','Reference',*data])
   for i,r in enumerate(base):w.writerow([r['src'],r['a'],*[v[i]['pred'] for v in data.values()]])
 Path('direct/'+split+'-results.json').write_text(json.dumps(report,indent=2))
if __name__=='__main__':main(sys.argv[1])
