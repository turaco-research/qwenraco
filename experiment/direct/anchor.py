from direct.run import *
from mlx_lm.models.base import create_attention_mask
def anchor(m,t):
 found={}
 for b in batches(read('data/probe'),12):
  xs=[encode(t,x) for x,_ in b]
  h=m.model.embed_tokens(pad([s+s for s in xs]))
  mask=create_attention_mask(h)
  B,L,_=h.shape
  for i,l in enumerate(m.layers):
   if not l.is_linear:
    a=l.self_attn
    x=l.input_layernorm(h)
    q,g=mx.split(a.q_proj(x).reshape(B,L,8,512),2,axis=-1)
    k=a.k_norm(a.k_proj(x).reshape(B,L,2,256))
    z=np.array(mx.concatenate([x,q.reshape(B,L,-1),g.reshape(B,L,-1),k.reshape(B,L,-1)],axis=-1).astype(mx.float32))
    for j,s in enumerate(xs):
     n=len(s)
     found.setdefault(i,[]).append(np.stack([z[j,0],z[j,1:n-1].mean(0),z[j,n-1],z[j,n:2*n-1].mean(0)]))
   h=l(h,None if l.is_linear else mask)
 np.savez('direct/anchor.npz',**{str(i):np.mean(arr,axis=0) for i,arr in found.items()})
if __name__=='__main__':anchor(*load('model'))
