from evaluate import chat as original_chat
from direct.edit import *
from direct.build import sha
import subprocess
subprocess.run(['shasum','-a','256','-c','direct/freeze.sha256'],check=True)
name=Path('direct/selected.txt').read_text().strip()
dest='direct/Kamtok-Direct'
assert read(dest+'/edit')['modified']==sha(next(Path(dest).glob('model*.safetensors')))
m,t=load(dest)
score(m,t,'reload','validation')
assert read('direct/reload-validation')==read('direct/stop'+name+'-validation')
score(m,t,'final','test')
del m,t
mx.clear_cache()
m,t=load('model')
# Secondary comparisons. No instruction is ever used in the edited checkpoint.
ev.chat=lambda tok,x:original_chat(tok,'Translate into Cameroonian Pidgin English: '+x)
rows=read('direct/test')
for r in rows:r['nll']=None
ev.generate(m,t,rows)
for r in rows:del r['nll']
write('direct/instructed-test',rows)
ev.chat=encode
E=m.model.embed_tokens.weight
for label,kind in [('structural',name.rsplit('_',1)[0]),('shuffled',name.rsplit('_',1)[0]+'_shuffle')]:
 m.model.embed_tokens.weight=E
 if label=='structural':apply(m,t,kind)
 else:apply(m,t,'0_shuffle_low' if name.endswith('_light') else '0_shuffle')
 score(m,t,label,'test')
