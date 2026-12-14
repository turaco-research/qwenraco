"""Corpus geometry using binary sentence incidence over the existing vocabulary."""
from collections import Counter
import numpy as np
from tokenizers import Tokenizer
import pyarrow.parquet as pq
from pathlib import Path
from evaluate_stub import write

def collect():
    tok=Tokenizer.from_file('model/tokenizer.json')
    rows=pq.read_table('data/train.parquet',columns=['eng','wes']).to_pylist()
    codes={}
    for k in ('eng','wes'):
        seqs=[a.ids for a in tok.encode_batch([r[k] for r in rows])]
        codes[k]=seqs
    a,b=codes.values()
    counts=[Counter(i for s in side for i in set(s)) for side in [a,b]]
    idx=np.array(sorted(i for i,c in (counts[0]|counts[1]).items() if c>=12 and tok.decode([i]).strip().isalpha()),dtype=np.int32)
    print(len(a),len(idx),[sum(map(len,side)) for side in [a,b]])
    ids={int(j):i for i,j in enumerate(idx)}
    # Binary overlap accumulated in strips. Position similarity distinguishes
    # tokens that share a topic from tokens in a similar relative location.
    n=len(idx)
    M=np.zeros((n,n),np.float32)
    dist=np.zeros_like(M)
    def points(s):
        return {ids[j]:(i+.5)/len(s) for i,j in enumerate(s) if j in ids}
    for l,r in zip(a,b):
        x,y=points(l),points(r)
        if not x or not y:continue
        ix=np.ix_(list(x),list(y))
        M[ix]+=1
        dist[ix]+=np.abs(np.subtract.outer(list(x.values()),list(y.values())))
    F=np.array([[c[j] for j in idx] for c in counts],dtype=np.float32)
    edge=np.array([tok.decode([int(i)]).startswith(' ') for i in idx])
    init=np.array([[Counter(row[0] for row in side)[i] for i in []] for side in (a,b)])
    starts=[Counter(row[0] for row in side) for side in (a,b)]
    init=np.array([[c[j] for j in idx] for c in starts],dtype=np.float32)
    np.savez_compressed('translation/counts.npz',idx=idx,F=F,edge=edge,N=len(a),init=init,M=M,dist=dist)
    write('translation/profile',dict(pairs=len(a),tokens=[sum(map(len,side)) for side in [a,b]],vocabulary=len(idx)))

def geometry(null=False):
    a=dict(np.load('translation/counts.npz'))
    M,D,F,N=a['M'],a['dist'],a['F'],float(a['N'])
    e,w=F
    co=M-np.outer(e,w)/N
    scale=np.sqrt(np.outer(e*(1-e/N)+10,w*(1-w/N)+10))
    corr=co/scale
    pos=np.exp(-3.0*D/(M+1.e-7))
    A=np.maximum(corr,0)*(.55+.45*pos)
    # Favor compatible word boundaries and sentence starts.
    start=(a['init']/(F+1))>.5
    compatible=np.equal.outer(a['edge'],a['edge']) & np.equal.outer(start[0],start[1])
    A*=np.where(compatible,1,.15)
    np.fill_diagonal(A,0)
    if null:
        rng=np.random.default_rng(289)
        A=A[rng.permutation(len(A))]
    return a,A
if __name__=='__main__':
    collect()
    a,A=geometry()
    t=Tokenizer.from_file('model/tokenizer.json')
    def word(i):return t.decode([int(a['idx'][i])])
    e,w=a['F']
    for i in np.argsort(e-w)[:48]:
        print(repr(word(i)),int(e[i]),int(w[i]),[(word(j),round(float(A[j,i]),2)) for j in np.argsort(-A[:,i])[:3]])
