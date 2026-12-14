from direct.run import *
from mlx_lm.models.base import create_attention_mask
def heads(m,t):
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
    q=a.rope(a.q_norm(q).transpose(0,2,1,3))
    k=a.rope(a.k_norm(a.k_proj(x).reshape(B,L,2,256)).transpose(0,2,1,3))
    A=(q@mx.repeat(k,4,axis=1).swapaxes(-1,-2))*a.scale
    P=np.array(mx.softmax(mx.where(mx.tril(mx.ones((L,L)))>0,A,-1e9).astype(mx.float32),axis=-1))
    for j,s in enumerate(xs):
     n=len(s)
     found.setdefault(i,[]).append(np.stack([np.diagonal(P[j,:,n-1:2*n-1,:n],offset=d,axis1=1,axis2=2).mean(-1) for d in (0,-1,1)]))
   h=l(h,None if l.is_linear else mask)
 rows=[]
 for i,arr in found.items():
  for j,(center,left,right) in enumerate(np.mean(arr,axis=0).T):
   rows.append([float(center-(left+right)/2),i,j,float(center),float(left),float(right)])
 rows.sort(reverse=True)
 write('direct/heads',rows)
 print(rows[:6])
if __name__=='__main__':heads(*load('model'))
