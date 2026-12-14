import evaluate as ev
from evaluate import *
def encode(t,x):return ids(t,x.strip()+'\n')
ev.chat=encode
def score(m,t,label,split):
 rows=read('direct/'+split)
 generate_only(m,t,rows)
 write('direct/'+label+'-'+split,rows)
 if split=='validation':print(label,summary(rows),flush=True)
def generate_only(m,t,rows):
 for batch in batches(rows,24):
  out=batch_generate(m,t,[encode(t,r['src']) for r in batch],max_tokens=64,return_token_ids=True,completion_batch_size=12,prefill_batch_size=6)
  for r,p,tok in zip(batch,out.texts,out.token_ids):
   r.update(pred=p,cap=int(len(tok)>=64),length=len(tok),chrf=chrf.sentence_score(p,[r['a']]).score,copy=int(p.strip().casefold()==r['src'].strip().casefold()))
if __name__=='__main__':
 m,t=load('model')
 for s in ['validation','test']:score(m,t,'base',s)
