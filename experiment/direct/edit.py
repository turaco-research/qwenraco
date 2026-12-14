from direct.run import *
from mt_focus import focus
from mt_metrics import rates

def apply(m,t,name):
 assert Path('direct/baseline.sha256').exists()
 X,Y=np.load('direct/states.npy')
 fields=name.split('_')
 if 'echo' in fields:X,Y=np.load('direct/echo.npy')
 if 'hybrid' in fields:
  A,B=np.load('direct/echo.npy')
  Y[:,:,:2048]+=B[:,:,:2048]-A[:,:,:2048]
 strength=float(fields[0])
 if strength:
  prev=0
  for i,l in enumerate(m.layers):
   if i<2 or i>20:continue
   D=Y[i,:,:1024]-X[i,:,:1024]
   V=D-prev
   prev=D
   if 'start' in fields:V[[0,2,3]]=0
   elif 'full' not in fields:V[0]=0
   if 'att' in fields:V=(Y[i,:,1024:2048]-X[i,:,1024:2048])
   U=X[i,:,2048:-1024]
   delta=(np.linalg.pinv(U)@V).T
   w=l.mlp.down_proj
   w.weight=(w.weight.astype(mx.float32)+mx.array(strength*delta)).astype(mx.bfloat16)
   mx.eval(w.weight)
 for field in fields:
  if field.startswith('gain'):
   gain=float(field[4:])
   for _,i,j,*rest in read('direct/heads')[:(1 if 'one' in fields else 4)]:
    w=m.layers[i].self_attn.o_proj
    v=mx.ones((8,1)).at[j].add(gain-1)
    w.weight=(w.weight*mx.repeat(v,256,axis=0).T).astype(mx.bfloat16)
    mx.eval(w.weight)
  if field.startswith('pin'):
   scale=float(field[3:])
   with np.load('direct/anchor.npz') as stats:
    for _,i,j,*rest in read('direct/heads')[:4]:
     a=m.layers[i].self_attn
     z=stats[str(i)]
     key=np.linalg.pinv(z[:,:1024])[:,2]
     q=z[:,1024:3072].reshape(4,8,-1)[:,j]
     g=z[:,3072:5120].reshape(4,8,-1)[:,j]
     k=z[:,5120:].reshape(4,2,-1)[:,j//4]
     d=(k[0]-k[1])*np.array(a.q_norm.weight.astype(mx.float32))
     d[:64]=0
     shift=d*(np.linalg.norm(q[2])/np.linalg.norm(d))
     delta=np.outer(np.r_[shift,g[3]-g[2]],key)
     w=a.q_proj
     w.weight=w.weight.at[j*512:(j+1)*512].add(mx.array(scale*delta).astype(mx.bfloat16))
     mx.eval(w.weight)
 if 'lex' in fields:focus(m,'focus')
 if 'light' in fields:focus(m,'focuslow')
 if 'shuffle' in fields:focus(m,'focusshufflelow' if 'low' in fields else 'focusshuffle')
 E=m.model.embed_tokens
 eos=t.eos_token_id
 H=X[-1,:,-1024:]
 old=E.weight[eos].astype(mx.float32)
 row=E.weight[ids(t,'\n')[0]].astype(mx.float32)*1.1
 E.weight=E.weight.at[eos].add((row-old).astype(mx.bfloat16))
 mx.eval(E.weight)
if __name__=='__main__':
 m,t=load('model')
 E=m.model.embed_tokens.weight
 W=[l.mlp.down_proj.weight for l in m.layers]
 O=[(l.self_attn.o_proj,l.self_attn.o_proj.weight) for l in m.layers if not l.is_linear]
 O.extend((l.self_attn.q_proj,l.self_attn.q_proj.weight) for l in m.layers if not l.is_linear)
 for name in sys.argv[1:]:
  for proj,orig in O:proj.weight=orig
  m.model.embed_tokens.weight=E
  for w,l in zip(W,m.layers):l.mlp.down_proj.weight=w
  apply(m,t,name)
  name='stop'+name; score(m,t,name,'validation')
  rows=read('direct/'+name+'-validation')
  print(rates(rows),[r['pred'][:80] for r in rows[:3]],flush=True)
