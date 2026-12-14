from direct.run import *
from mt_focus import focus
from mt_metrics import rates

def apply(m,t,name):
 assert Path('direct/baseline.sha256').exists()
 X,Y=np.load('direct/states.npy')
 fields=name.split('_')
 strength=float(fields[0])
 if strength:
  prev=0
  for i,l in enumerate(m.layers):
   if i<2 or i>20:continue
   D=Y[i,:,:1024]-X[i,:,:1024]
   V=D-prev
   prev=D
   if 'start' in fields:V[[0,2,3]]=0
   else:V[0]=0
   if 'att' in fields:V=(Y[i,:,1024:2048]-X[i,:,1024:2048])
   U=X[i,:,2048:-1024]
   delta=(np.linalg.pinv(U)@V).T
   w=l.mlp.down_proj
   w.weight=(w.weight.astype(mx.float32)+mx.array(strength*delta)).astype(mx.bfloat16)
   mx.eval(w.weight)
 if 'lex' in fields:focus(m,'focus')
 E=m.model.embed_tokens
 eos=248044
 H=X[-1,:,-1024:]
 old=E.weight[eos].astype(mx.float32)
 row=E.weight[ids(t,'\n')[0]].astype(mx.float32)*1.1
 E.weight=E.weight.at[eos].add((row-old).astype(mx.bfloat16))
 mx.eval(E.weight)
if __name__=='__main__':
 m,t=load('model')
 E=m.model.embed_tokens.weight
 W=[l.mlp.down_proj.weight for l in m.layers]
 for name in sys.argv[1:]:
  m.model.embed_tokens.weight=E
  for w,l in zip(W,m.layers):l.mlp.down_proj.weight=w
  apply(m,t,name)
  score(m,t,name,'validation')
  rows=read('direct/'+name+'-validation')
  print(rates(rows),[r['pred'][:80] for r in rows[:3]],flush=True)
