import os
os.environ['HF_HUB_OFFLINE']='1'
from pathlib import Path
import math, json, time, sys, re
import numpy as np
from sacrebleu.metrics import CHRF
import mlx.core as mx
from mlx_lm import load
from mlx_lm.generate import batch_generate
mx.set_cache_limit(1200*1024**2)
chrf=CHRF()
def read(name):return json.loads(Path(name+'.json').read_text())
def write(name,obj):Path(name+'.json').write_text(json.dumps(obj,ensure_ascii=False,indent=1)+'\n')
def chat(t,q):
    return list(t.apply_chat_template([dict(role='user',content=q)],add_generation_prompt=True,enable_thinking=False,tokenize=True,return_dict=False))
def ids(t,x):return t.encode(x,add_special_tokens=False)
def batches(data,n):
    for i in range(0,len(data),n):yield data[i:i+n]
def pad(data):
    k=max(map(len,data))
    return mx.array([list(x)+[0]*(k-len(x)) for x in data])
def forced(m,t,rows):
    # Right padding cannot affect earlier positions in a causal model.
    samples=[]
    for r in rows:
        a=chat(t,r['q'])
        b=ids(t,r['a']) if r['task'] not in ['meaning','culture','arc'] else []
        samples.append((a+b,len(a),r))
    labels=mx.array([ids(t,x)[0] for x in 'ABCD'])
    for group in batches(sorted(samples,key=lambda x:len(x[0])),10):
        h=m.model(pad([s for s,_,_ in group]))
        H=[]; targets=[]
        for i,(s,k,r) in enumerate(group):
            H.append(h[i,k-1:max(k,len(s)-1)])
            targets+=s[k:] or [0]
        l=m.model.embed_tokens.as_linear(mx.concatenate(H)).astype(mx.float32)
        z=mx.logsumexp(l,axis=-1)-l[mx.arange(len(targets)),mx.array(targets)]
        choices=l[:,labels]
        mx.eval(z,choices)
        z=np.array(z);choices=np.array(choices)
        off=0
        for s,k,r in group:
            n=len(s)-k
            if n:
                r.update(n=n,nll=float(z[off:off+n].mean()),first=float(z[off]))
            else:
                v=choices[off,:(4 if r['task']=='arc' else 2)]
                r.update(logits=v.tolist(),pred='ABCD'[v.argmax()],ok=int(v.argmax()=='ABCD'.index(r['a'])))
            off+=max(n,1)
def generate(m,t,rows):
    for limit in [12,64]:
        group=[r for r in rows if 'nll' in r and (12 if r['task'] in ['reason','instruction','english'] else 64)==limit]
        for batch in batches(group,32):
            out=batch_generate(m,t,[chat(t,r['q']) for r in batch],max_tokens=limit,return_token_ids=True,completion_batch_size=16,prefill_batch_size=8)
            for r,p,tok in zip(batch,out.texts,out.token_ids):
                r.update(pred=p,cap=int(len(tok)>=limit),length=len(tok))
                if limit==12:r['ok']=int(p.strip().rstrip('.').casefold()==r['a'].casefold())
                else:
                    r['chrf']=chrf.sentence_score(p,[r['a']]).score
                    if 'src' in r:r['copy']=int(p.strip().casefold()==r['src'].strip().casefold())
def summary(rows):
    out={}
    for task in dict.fromkeys(r['task'] for r in rows):
        sub=[r for r in rows if r['task']==task]
        d={'count':len(sub)}
        for k in ['nll','first','ok','chrf','copy','cap','length']:
            if k in sub[0]:d[k]=round(float(np.mean([r[k] for r in sub])),5)
        if task in ['meaning','culture']:
            d['both']=np.mean([a['ok']*b['ok'] for a,b in batches(sub,2)]).item()
            d['balanced']=np.mean([int(a['logits'][0]-a['logits'][1]>b['logits'][0]-b['logits'][1]) for a,b in batches(sub,2)]).item()
        if 'chrf' in d:d['corpus']=chrf.corpus_score([x['pred'] for x in sub],[[x['a'] for x in sub]]).score
        out[task]=d
    return out
def run(m,t,name,split,gen=True):
    start=time.monotonic()
    rows=read('data/'+split)
    forced(m,t,rows)
    if gen:generate(m,t,rows)
    dest='results/'+name+'-'+split
    write(dest,rows);write(dest+'-summary',summary(rows))
    print(dest,round(time.monotonic()-start,1),mx.get_peak_memory(),flush=True)
    if split=='dev': print(json.dumps(summary(rows),indent=1))
if __name__=='__main__':
    m,t=load(sys.argv[1])
    print(chat(t,'Hello'))
    for split in sys.argv[3:]:run(m,t,sys.argv[2],split)
