from direct.edit import *
if __name__=='__main__':
 m,t=load('model')
 E=m.model.embed_tokens.weight
 W=[l.mlp.down_proj.weight for l in m.layers]
 O=[(l.self_attn.o_proj,l.self_attn.o_proj.weight) for l in m.layers if not l.is_linear]
 lex=None
 O.extend((l.self_attn.q_proj,l.self_attn.q_proj.weight) for l in m.layers if not l.is_linear)
 for name in sys.argv[1:]:
  for proj,orig in O:proj.weight=orig
  m.model.embed_tokens.weight=E
  for w,l in zip(W,m.layers):l.mlp.down_proj.weight=w
  if name.endswith('_lex') and lex is not None:
   apply(m,t,name[:-4])
   m.model.embed_tokens.weight=lex
  else:
   apply(m,t,name)
   if name.endswith('_lex'):lex=m.model.embed_tokens.weight
  name='stop'+name
  score(m,t,name,'validation')
  rows=read('direct/'+name+'-validation')
  print(rates(rows),[r['pred'][:80] for r in rows[:3]],flush=True)
