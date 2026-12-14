from direct.edit import *
from geometry import base_array
from edits import bits
import shutil,hashlib
def sha(p):
 with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def build(name):
 src=Path('model')
 p=next(src.glob('model*.safetensors'))
 assert sha(p)=='04b1c301231dd422b8860db31311ab2721511346a32cb1e079c4c4e5f1fe4696'
 m,t=load('model')
 apply(m,t,name)
 dest=Path('direct/Kamtok-Direct')
 dest.mkdir()
 for f in ('config.json','model.safetensors.index.json','tokenizer_config.json','tokenizer.json','chat_template.jinja','LICENSE',p.name):
  shutil.copyfile(src/f,dest/f)
 report={}
 with (dest/p.name).open('r+b') as out:
  for key,w in [(f'layers.{i}.mlp.down_proj.weight',l.mlp.down_proj.weight) for i,l in enumerate(m.layers)]+[(f'layers.{i}.self_attn.o_proj.weight',l.self_attn.o_proj.weight) for i,l in enumerate(m.layers) if not l.is_linear]+[(f'layers.{i}.self_attn.q_proj.weight',l.self_attn.q_proj.weight) for i,l in enumerate(m.layers) if not l.is_linear]+[('embed_tokens.weight',m.model.embed_tokens.weight)]:
   x=base_array(key)
   b=bits(w)
   n=0
   for j in range(0,len(x),1024):
    a=x[j:j+1024]
    z=b[j:j+1024]
    count=int((a!=z).sum())
    if count:
     n+=count
     out.seek(x.offset+j*x.strides[0])
     out.write(z.tobytes())
   if n:report[key]=n
 meta=dict(candidate=name,base=sha(p),modified=sha(dest/p.name),tensors=report,changed=sum(report.values()))
 write(str(dest/'edit'),meta)
 (dest/'NOTICE.txt').write_text('Qwen/Qwen3.5-0.8B (Apache 2.0), modified embeddings and decoder weights per edit.json. Research only, unreliable translations. Statistics from Turaco Research, derived from michsethowusu MT560 (CC BY 4.0). https://huggingface.co/datasets/turaco-research/Turaco-NLLB-mt-en-wes-cleaned-dataset https://creativecommons.org/licenses/by/4.0/\n')
 print(meta,flush=True)
if __name__=='__main__':build(Path('direct/selected.txt').read_text().strip())
