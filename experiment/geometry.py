from pathlib import Path
import numpy as np
from tokenizers import Tokenizer
from collections import Counter
import json
def base_array(key):
    path=next(Path('model').glob('model*.safetensors'))
    with path.open('rb') as f:
        n=int.from_bytes(f.read(8),'little')
        info=json.loads(f.read(n))['model.language_model.'+key]
    assert info['dtype']=='BF16'
    return np.memmap(path,dtype='<u2',mode='r',offset=8+n+info['data_offsets'][0],shape=tuple(info['shape']))
def fp32(x):return (x.astype('uint32')<<16).view('float32')
def lexicon():
    t=Tokenizer.from_file('model/tokenizer.json')
    pairs=json.loads(Path('data/probe.json').read_text())
    e,w=[Counter(j for row in side for j in t.encode(row).ids) for side in zip(*pairs)]
    idx=np.array(sorted(j for j in (e|w) if max(e[j],w[j])>=3 and t.decode([j]).strip().isalpha()))
    a,b=[np.array([c[j] for j in idx]) for c in (e,w)]
    s=np.log((b+1)/(a+1)*sum(e.values())/sum(w.values()))
    s=np.clip(s,-2,2).astype('float32')
    return idx,s,t
def centroid():
    idx,s,t=lexicon()
    norm=fp32(base_array('norm.weight'))+1
    E=fp32(base_array('embed_tokens.weight')[idx])*norm
    # Cancel shared directions common to English and Pidgin.
    X=E-E.mean(axis=0)
    X=X/np.linalg.norm(X,axis=1,keepdims=True)
    v=s@X
    return v/np.linalg.norm(v),E
if __name__=='__main__':
    idx,s,t=lexicon()
    v,E=centroid()
    print(len(idx),np.percentile(np.linalg.norm(E,axis=1),[0,50,100]))
    print([(t.decode([int(idx[i])]),round(float(s[i]),1),round(float(E[i]@v),2)) for i in np.argsort(-s)[:35]])
    print('positive',np.mean((E@v)[s>1]),'negative',np.mean((E@v)[s<-1]))
    A=base_array('embed_tokens.weight')
    logits=fp32(A[:245000])@(v*(1+fp32(base_array('norm.weight'))))
    print([(t.decode([int(i)]),round(float(logits[i]),2)) for i in np.argsort(-logits)[:30]])
