from pathlib import Path
import json
def read(n):return json.loads(Path(n+'.json').read_text())
def write(n,x):Path(n+'.json').write_text(json.dumps(x,indent=1,ensure_ascii=False)+'\n')
