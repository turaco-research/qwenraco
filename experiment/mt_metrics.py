from evaluate_stub import *
from collections import Counter
import re,statistics
def words(x):return Counter(re.findall(r"[^\W\d_]+",x.casefold()))
def novelty(r):
    a=words(r['src'])
    ref=words(r['a'])-a
    pred=words(r['pred'])-a
    return sum((ref&pred).values()),sum(pred.values()),sum(ref.values())
def f1(n,p,r):return 200*n/max(1,p+r)
def rates(rows):
    vals=[novelty(r) for r in rows]
    n,p,r=map(sum,zip(*vals))
    return dict(correct=n,generated=p,reference=r,precision=100*n/max(1,p),recall=100*n/max(1,r),micro=f1(n,p,r),macro=statistics.mean(f1(*row) for row in vals))
if __name__=='__main__':
    for p in sorted(Path('translation').glob('*-validation.json'),key=lambda p:p.stat().st_mtime):
        if p.name.startswith('.'):continue
        rows=json.loads(p.read_text())[::2]
        print(p.name.split('-validation')[0].ljust(24),*(f'{v:.2f}' for v in rates(rows).values()))
