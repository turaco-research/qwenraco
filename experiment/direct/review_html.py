"""Generate a local, blind-by-default comparison. No third-party scripts or network."""
from evaluate_stub import *
import random
rng=random.Random(3107)
a=read('direct/instructed-test')
b=read('direct/final-test')
items=[]
for i,(x,y) in enumerate(zip(a,b)):
 assert x['src']==y['src']
 order=[['Original, instructed',x['pred']],['Edited, raw input',y['pred']]]
 rng.shuffle(order)
 items.append([i+1,x['src'],x['a'],order])
rng.shuffle(items)
template="""<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width, initial-scale=1">
<title>Kamtok • Paired review</title>
<style>body{margin:4vw auto;max-width:980px;padding:0 22px;background:#f6f5ee;color:#192f30;font:17px/1.5 system-ui}header,nav,section{display:flex;justify-content:space-between;align-items:center;gap:12px;flex-wrap:wrap}h1{font-size:30px;letter-spacing:-1px}h2{font-size:14px;letter-spacing:1px;color:#226851}article{flex:1;align-self:stretch;min-width:245px;background:white;padding:15px 25px;border:1px solid #cad4ca;border-radius:12px}p{white-space:pre-wrap;overflow-wrap:anywhere}button,select{border:1px solid #b6c7bc;background:white;color:#114839;font:inherit;border-radius:6px;padding:6px 12px;cursor:pointer}button:hover{background:#deeee7}small{color:#4b5c55}summary{cursor:pointer}details{margin:22px 0}label{display:block;margin:10px 0}select{float:right;padding:2px 6px}#source{font-size:22px}#idx{font-variant-numeric:tabular-nums}</style>
<header><h1>Kamtok translation review</h1><span id=idx></span></header>
<nav><button id=back>← Previous</button><button id=next>Next →</button><button id=show>Reveal models</button><button id=save>Save ratings</button></nav>
<p id=source></p><section id=pair></section>
<details id=ref><summary>Corpus reference</summary><p id=gold></p></details>
<small>Rate each dimension from 1 (poor) to 5 (excellent). Check that people, actions, time, negation and names survive. Judge naturalness by local usage, allowing spelling variation. The reference can be noisy. Model order varies by item. Ratings stay in this tab until you save them. Reloading clears ratings.</small>
<p><small>English and references from Turaco Research, derived from michsethowusu MT560, CC BY 4.0. Filtered sample. See METHODS.md for attribution and design.</small></p>
<script>
const data=DATA,ratings={},get=id=>document.getElementById(id);
let pos=0,blind=true;
function draw(){
 const [id,s,t,models]=data[pos];get('idx').textContent=(pos+1)+' / '+data.length+' · pair '+id;
 get('source').textContent=s;get('gold').textContent=t;get('ref').open=false;
 get('pair').replaceChildren();get('show').textContent=blind?'Reveal models':'Hide models';
 models.forEach(([name,pred],j)=>{
 const el=document.createElement('article'),title=document.createElement('h2'),text=document.createElement('p');
 title.textContent=blind?'VERSION '+'AB'[j]:name;text.textContent=pred||'∅';el.append(title,text);
 for(const key of ['Meaning','Grammar','Naturalness']){
 const label=document.createElement('label'),select=document.createElement('select'),k=[id,name,key].join(' | ');
 label.textContent=key;for(const value of ['–',1,2,3,4,5])select.add(new Option(value,value));select.value=ratings[k]||'–';
 select.onchange=()=>ratings[k]=select.value;label.append(select);el.append(label)}
 get('pair').append(el)})}
get('back').onclick=()=>{pos=Math.max(0,pos-1);draw()};get('next').onclick=()=>{pos=Math.min(data.length-1,pos+1);draw()};
get('show').onclick=()=>{blind=!blind;draw()};
get('save').onclick=()=>{let a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify(ratings,null,2)],{type:'application/json'}));a.download='kamtok-ratings.json';a.click()};draw()
</script>"""
Path('direct/review.html').write_text(template.replace('DATA',json.dumps(items).replace('<',r'\u003c')))
