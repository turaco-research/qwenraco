"""Offline inference. Accepts one raw English sentence from argv or stdin."""
import os,sys
from pathlib import Path
os.environ['HF_HUB_OFFLINE']='1'
os.environ['TRANSFORMERS_OFFLINE']='1'
from mlx_lm import load,generate
if __name__=='__main__':
 model,tok=load(str(Path(__file__).resolve().parent/'Kamtok-Direct'))
 for line in ([' '.join(sys.argv[1:])] if sys.argv[1:] else sys.stdin):
  if not line.strip():continue
  tokens=tok.encode(line.strip()+'\n',add_special_tokens=False)
  print(generate(model,tok,prompt=tokens,max_tokens=64,verbose=False),flush=True)
