"""Static token-space transport from centered, aligned sentence incidences.
No runtime routing, no pair list, no learned parameters or lexical exceptions.
"""
from evaluate import *
from mt_geometry import geometry
from edits import published

def design():
    from tokenizers import Tokenizer
    from collections import Counter
    import pyarrow.parquet as pq
    t=Tokenizer.from_file('model/tokenizer.json')
    # Estimate how frequently each token ends at a word boundary.
    a,C=geometry()
    pieces=[t.decode([int(i)]) for i in a['idx']]
    standalone=[]
    for k in ['eng','wes']:
        rows=pq.read_table('data/train.parquet',columns=[k]).column(0).to_pylist()
        seq=t.encode_batch(rows)
        freq=Counter()
        full=Counter()
        for row,enc in zip(rows,seq):
            for token,(s,e) in zip(enc.ids,enc.offsets):
                freq[token]+=1
                if (e==len(row) or not row[e].isalpha()) and (s==0 or not row[s].isalpha() or not row[s-1].isalpha()):full[token]+=1
        standalone.append([full[j]/max(1,freq[j]) for j in a['idx']])
    np.save('translation/whole.npy',np.array(standalone,dtype=np.float32))

def transport(shuffled=False,fragments=False):
    a,C=geometry()
    e,w=a['F']
    full=np.load('translation/whole.npy')
    # Association strength is discounted for pairs frequent on the wrong side
    # and incomplete subword pieces. Soft weights retain ambiguity.
    logodds=np.log((w+4)/(e+4))
    surplus=np.clip(logodds/1.5,0,1)
    deficit=np.clip(-logodds/1.5,0,1)
    src=deficit*full[0]
    dst=surplus*full[1]
    if fragments:dst=surplus*np.maximum(full[1],.7)
    G=C*np.sqrt(np.outer(src,dst))
    if shuffled:
        rng=np.random.default_rng(433)
        # Reassign source rows only within frequency bands of the eligible rows
        active=np.where(src>.1)[0]
        active=active[np.argsort(e[active])]
        for group in np.array_split(active,10):G[group]=G[rng.permutation(group)]
    P=G**4
    P/=np.maximum(1e-12,P.sum(axis=0))
    conf=np.minimum(1,G.max(axis=0)/.19)*np.minimum(1,(w/70)**.5)
    return a,P,conf,G,logodds

def edit(m,kind):
    if kind.startswith('p50+'):
        published(m)
        kind=kind[4:]
    a,P,conf,G,odds=transport('shuf' in kind,'frag' in kind)
    emb=m.model.embed_tokens
    idx=mx.array(a['idx'])
    e=np.array(emb.weight[idx].astype(mx.float32))
    destination=P.T@e
    alpha=.84
    if 'soft' in kind:alpha=.48
    if 'strong' in kind:alpha=.98
    if 'raw' in kind:alpha=0
    q=conf[:,None]*alpha
    mapped=e*(1-q)+destination*q
    if 'gain' in kind:
        # Keep the new rows competitive with their English neighbors when
        # reading the same hidden vector through the tied output head.
        mapped*=1+.19*q
    if 'shrink' in kind:
        mapped*=1-.15*np.clip(G.max(axis=1,keepdims=True)/.21,0,1)
    if 'untie' in kind:
        # Diagnostic only. Standard output projection copied before changing
        # the input rows. The paired evaluation code also uses this projection.
        import mlx.nn as nn
        lm=m.language_model
        lm.lm_head=nn.Linear(1024,248320,bias=False)
        lm.lm_head.weight=emb.weight
        lm.args.tie_word_embeddings=False
    emb.weight=emb.weight.at[idx].add(mx.array(mapped-e).astype(mx.bfloat16))
    mx.eval(emb.weight)
    return idx

if __name__=='__main__':design()
