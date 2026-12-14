"""Translation-only edits. Resolve collisions through soft mutual association.
No inference paths or model wrappers are changed."""
from mt_edit import *
from geometry import base_array,fp32
from tokenizers import Tokenizer

def basis():
    # Build dual axes for mean output states from the original 96 training probes.
    z=dict(np.load('results/probes.npz'))
    def state(s):
        v=z[s][23,:1024]
        scale=np.sqrt(np.mean(v**2+z[s+'std'][23,:1024]**2))
        return (fp32(base_array('norm.weight'))+1)*v/scale
    H=np.stack([state(s) for s in ('c0','r0','c1','w1','r1','y1')])
    return H,np.linalg.pinv(H).T

def focus(m,kind):
    if 'p50' in kind:published(m)
    a,P,conf,G,odds=transport('shuffle' in kind)
    E=m.model.embed_tokens
    idx=mx.array(a['idx'])
    e=np.array(E.weight[idx].astype(mx.float32))
    # Discount links whose source is much more strongly associated elsewhere.
    # Increase weight of associations supported by shared stems.
    t=Tokenizer.from_file('model/tokenizer.json')
    terms=[t.decode([int(i)]).strip().lower() for i in a['idx']]
    i,j=np.where(G>.06)
    same=np.array([len(terms[l])>=4 and len(terms[r])>=3 and (terms[l].startswith(terms[r]) or terms[r].startswith(terms[l])) for l,r in zip(i,j)])
    if 'shuffle' not in kind:G[i[same],j[same]]*=1.45
    A=G/np.maximum(G.max(axis=1,keepdims=True),.05)
    B=(G**6)*A**2
    P=B/np.maximum(B.sum(axis=0),1e-14)
    peak=G.max(axis=0)
    full=np.load('translation/whole.npy')
    F=a['F']
    # Suppress word fragments, minority senses and rare coincidences.
    q=np.clip((peak-.085)/.115,0,1)*np.minimum(1,np.sqrt(F[1]/55))*np.clip(full[1]*1.3,0,1)
    if 'wide' in kind:q=np.maximum(q,np.minimum(1,conf*1.12))
    out=P.T@e
    if 'polar' in kind:
        # Instead of a global boost, make the lexical prior conditional
        # on the natural output state's projections onto the WES means.
        H,K=basis()
        M=e+q[:,None]*(out-e)
        diff=(M-e)@H.T
        # Cancel average drift for English generation and raw English.
        shift=np.zeros_like(diff)
        shift[:,[1,4,5]]=-diff[:,[1,4,5]]
        shift[:,[0,2,3]]=q[:,None]*np.array([.8,1.9,1.35])
        M+=shift@K
    else:
        gain=.07 if 'low' in kind else .135
        M=e+q[:,None]*((1+gain)*out-e)
    E.weight=E.weight.at[idx].add(mx.array(M-e).astype(mx.bfloat16))
    mx.eval(E.weight)

def apply_mt(m,kind):
    if kind.startswith('focus'):focus(m,kind)
    else:edit(m,kind)
