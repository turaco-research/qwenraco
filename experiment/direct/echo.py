from direct.run import *
from mlx_lm.models.base import create_attention_mask
from mlx_lm.models.qwen3_next import swiglu

def probe(m,t):
 pairs=[(x,x) for x,_ in read('data/probe')]
 sums=[]
 for pref in [False,True]:
  seq=[]
  for i,(x,y) in enumerate(pairs):
   context=''.join(a.strip()+'\n'+b.strip()+'\n\n' for a,b in (pairs[i-1],pairs[i-2],pairs[i-3])) if pref else ''
   p=ids(t,context+x.strip()+'\n')
   seq.append((p+ids(t,y),len(p),len(ids(t,context))))
  rows=[]
  for b in batches(sorted(seq,key=lambda s:len(s[0])),8):
   v=pad([s for s,*_ in b])
   h=m.model.embed_tokens(v)
   mask=create_attention_mask(h)
   pool=np.zeros((len(b),4,h.shape[1]),np.float32)
   for j,(s,k,o) in enumerate(b):
    pool[j,0,o:k-1]=1
    pool[j,1,k-1]=1
    pool[j,2,k:len(s)-1]=1
    pool[j,3,len(s)-1]=1
   P=mx.array(pool/np.maximum(1,pool.sum(-1,keepdims=True)))
   pack=[]
   for layer in m.layers:
    att=layer.linear_attn if layer.is_linear else layer.self_attn
    a=att(layer.input_layernorm(h),None if layer.is_linear else mask,None)
    h=h+a
    z=layer.post_attention_layernorm(h)
    u=swiglu(layer.mlp.gate_proj(z),layer.mlp.up_proj(z))
    h=h+layer.mlp.down_proj(u)
    pack.append(P@mx.concatenate([h,a,u,m.model.norm(h)],-1).astype(mx.float32))
   if not rows:print('check',mx.max(mx.abs(m.model.norm(h)-m.model(v))).item(),flush=True)
   rows.append(np.array(mx.stack(pack,axis=1)))
  sums.append(np.concatenate(rows).mean(axis=0))
 np.save('direct/echo.npy',np.stack(sums))
 for i,(r,s) in enumerate(zip(*sums)):
  print(i,*[np.linalg.norm((s-r)[:,k:k+1024],axis=1).round(2) for k in [0,1024]])
if __name__=='__main__':probe(*load('model'))
