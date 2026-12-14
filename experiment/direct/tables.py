from evaluate_stub import *
d=read('direct/test-results')
r=read('direct/robustness')['no_shared_source_4gram']
print('no 4gram',r['n'])
for k,v in read('direct/markers').items():
 print(k, v['ref'], v['output'],v['matched'],round(v['micro'],2),v['added_digits'],v['top'][:5])
for k in ['base','instructed','structural','shuffled','final','copy']:
 print(k,*(round(r['models'][k][j],2) for j in ('chrf','micro')))
rows=read('direct/final-test')
b=read('direct/instructed-test')
for i,x in sorted(enumerate(rows),key=lambda p:-p[1]['chrf'])[:8]+list(enumerate(rows))[:6]:
 print(i+1,x['src'],'|',x['a'],'|',b[i]['pred'][:90],'|',x['pred'][:110])
