"""report.txt and a single-file workshop.html (open it in a browser, no server)."""
import json
import os


def _line(name, s):
    return (f"{name:9s} right {s['right']:.3f}  tokens/puzzle {s['tokens']:7.1f}  reflex {s['reflex']:2d} "
            f"(right {s['reflex_right']})  qwen right {s['qwen_right']:2d}  fit-but-wrong {s['fit_but_wrong']:2d}  "
            f"failed {s['failed']:2d}  |  not reachable by reflex: {s['hard_n']:2d}, right {s['hard_right']:.3f}")


def write_text(res, out):
    L = [f"GridPuzzles  |  {res['thinker']}  |  {res['minutes']} min", ""]
    prev = 0
    for d in res["days"]:
        L.append(f"Day {d['day']}  (library at dawn: {prev})")
        prev = len(d["library"])
        L.append("  " + _line("creature", d["sum_creature"]))
        L.append("  " + _line("twin", d["sum_twin"]))
        n = d["night"]
        L.append(f"  night: kept {[k['name'] for k in n['kept']]}")
        if n["merged"]:
            L.append(f"         merged {[m['name'] for m in n['merged']]}")
        if n["pruned"]:
            L.append(f"         pruned {[p['name'] for p in n['pruned']]}")
        L.append(f"         library now {len(d['library'])}")
        L.append("")
    ex = res.get("exam")
    if ex:
        L += ["EXAM (combinations never seen during the days)", "  " + _line("creature", ex["sum_creature"]),
              "  " + _line("twin", ex["sum_twin"]), "", "  exam wins that depended on each tool:"]
        for t, ids in sorted(ex["depends"].items(), key=lambda kv: -len(kv[1])):
            L.append(f"    {t:30s} {len(ids)}  {' '.join(ids)}")
    with open(os.path.join(out, "report.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")


def _slim(res):
    """Drop the twin's sample code from the page to keep it small (results.json keeps everything)."""
    r = json.loads(json.dumps(res))
    for d in r["days"] + ([r["exam"]] if r.get("exam") else []):
        for rec in d["twin"]:
            for s in rec.get("samples", []):
                s["code"] = s["code"][:600]
    return r


def write_report(res, out):
    write_text(res, out)
    with open(os.path.join(out, "workshop.html"), "w", encoding="utf-8") as f:
        f.write(PAGE.replace("/*DATA*/null", json.dumps(_slim(res)).replace("</", "<\\/")))


PAGE = r"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>GridPuzzles workshop</title>
<style>
body{font-family:system-ui,sans-serif;background:#14161b;color:#e6e6e6;margin:0;padding:20px 28px}
h1{font-size:20px;margin:0 0 4px} .sub{color:#9aa;font-size:13px;margin-bottom:16px}
.tabs button{background:#232731;color:#ccc;border:0;padding:6px 12px;margin:0 4px 6px 0;border-radius:6px;cursor:pointer}
.tabs button.on{background:#4a6cf7;color:#fff}
.charts{display:flex;gap:18px;flex-wrap:wrap;margin:10px 0 18px}
.chart{background:#1c1f27;border-radius:8px;padding:10px}
.chart h3{font-size:13px;margin:0 0 6px;color:#bbc;font-weight:500}
.cards{display:flex;flex-wrap:wrap;gap:12px}
.card{background:#1c1f27;border-radius:8px;padding:10px;width:300px;cursor:pointer}
.card .fam{font-size:12px;color:#9ab;margin-bottom:6px}
.pair{display:flex;align-items:center;gap:6px} .arrow{color:#667}
.badges{margin-top:8px;font-size:12px;display:flex;gap:6px;flex-wrap:wrap}
.b{padding:2px 7px;border-radius:10px}
.reflex{background:#1f6f43}.qwen{background:#2d4f9e}.failed{background:#444}.wrong{background:#8a3b2a}
pre{background:#0f1115;padding:8px;border-radius:6px;font-size:11.5px;overflow:auto;max-height:340px;white-space:pre-wrap}
.detail{display:none;margin-top:8px}.card.open{width:640px}.card.open .detail{display:block}
table{border-collapse:collapse;font-size:12.5px} td,th{padding:4px 8px;border-bottom:1px solid #2a2e38;text-align:left;vertical-align:top}
.small{font-size:12px;color:#9aa}
</style></head><body>
<h1>GridPuzzles: a frozen Qwen that keeps the tools it writes</h1>
<div class="sub" id="sub"></div>
<div class="charts" id="charts"></div>
<div class="tabs" id="tabs"></div>
<div id="view"></div>
<script>
const R=/*DATA*/null;
const COL=['#111','#1e93ff','#f93c31','#4fcc30','#ffdc00','#999','#e53aa3','#ff851b','#87d8f1','#921231'];
function grid(g,px){const c=document.createElement('canvas');const h=g.length,w=g[0].length;
 const s=Math.max(4,Math.min(px||12,Math.floor(84/Math.max(h,w))));c.width=w*s;c.height=h*s;const x=c.getContext('2d');
 for(let i=0;i<h;i++)for(let j=0;j<w;j++){x.fillStyle=COL[g[i][j]];x.fillRect(j*s,i*s,s-1,s-1)}return c}
function el(t,cls,txt){const e=document.createElement(t);if(cls)e.className=cls;if(txt!=null)e.textContent=txt;return e}
function badge(who,r){const cls=r.route==='failed'?'failed':(r.right?r.route:'wrong');
 return el('span','b '+cls,`${who}: ${r.route}${r.route!=='failed'?(r.right?' ✓':' ✗'):''} · ${r.tokens} tok`)}
function chart(title,series,maxY){const W=300,H=140,P=28;const n=Math.max(...series.map(s=>s.v.length));
 const svg=`<svg width="${W}" height="${H}">`+[0,0.5,1].map(f=>`<line x1="${P}" x2="${W-6}" y1="${H-P-(H-P-8)*f}" y2="${H-P-(H-P-8)*f}" stroke="#2a2e38"/><text x="2" y="${H-P-(H-P-8)*f+4}" fill="#778" font-size="10">${+(maxY*f).toFixed(maxY<2?2:0)}</text>`).join('')+
 series.map(s=>{const pts=s.v.map((y,i)=>[P+(W-P-10)*(n<2?0.5:i/(n-1)),H-P-(H-P-8)*(y/maxY)]);
  return `<polyline fill="none" stroke="${s.c}" stroke-width="2" points="${pts.map(p=>p.join(',')).join(' ')}"/>`+pts.map(p=>`<circle cx="${p[0]}" cy="${p[1]}" r="3" fill="${s.c}"/>`).join('')}).join('')+
 series[0].v.map((_,i)=>`<text x="${P+(W-P-10)*(n<2?0.5:i/(n-1))-4}" y="${H-8}" fill="#778" font-size="10">${i+1}</text>`).join('')+'</svg>';
 const d=el('div','chart');d.innerHTML=`<h3>${title}</h3>`+svg+`<div class="small">`+series.map(s=>`<span style="color:${s.c}">■</span> ${s.n} `).join('')+'</div>';return d}
function cards(cs,ts){const wrap=el('div','cards');cs.forEach((r,i)=>{const t=ts[i];const c=el('div','card');
 c.appendChild(el('div','fam',`${r.id} · ${r.family.join(' → ')}`));const p=el('div','pair');
 p.appendChild(grid(r.train[0][0]));p.appendChild(el('span','arrow','→'));p.appendChild(grid(r.train[0][1]));c.appendChild(p);
 const bs=el('div','badges');bs.appendChild(badge('creature',r));bs.appendChild(badge('twin',t));c.appendChild(bs);
 const d=el('div','detail');d.appendChild(el('div','small','hidden program: '+r.prog.map(p=>p[0]+(p[1].length?'('+p[1].join(',')+')':'')).join(' → ')));
 const tp=el('div','pair');tp.appendChild(el('span','small','test: '));tp.appendChild(grid(r.test[0][0]));tp.appendChild(el('span','arrow','→'));tp.appendChild(grid(r.test[0][1]));
 if(r.outputs&&Array.isArray(r.outputs[0])){tp.appendChild(el('span','small',' creature made '));tp.appendChild(grid(r.outputs[0]))}d.appendChild(tp);
 d.appendChild(el('div','small','creature'+(r.uses&&r.uses.length?' (tools used: '+r.uses.join(', ')+')':'')+':'));
 d.appendChild(el('pre','',r.code||(r.samples&&r.samples[0]?'(no sample fit the examples)\n\nfirst sample:\n'+r.samples[0].code:'')));
 d.appendChild(el('div','small','twin:'));d.appendChild(el('pre','',t.code||(t.samples&&t.samples[0]?'(no sample fit the examples)\n\nfirst sample:\n'+t.samples[0].code:'')));
 c.appendChild(d);c.onclick=e=>{if(e.target.tagName!=='PRE')c.classList.toggle('open')};wrap.appendChild(c)});return wrap}
function nightView(d){const v=el('div');const n=d.night;const t=el('table');t.innerHTML='<tr><th>night '+d.day+'</th><th>tool</th><th>why / what</th></tr>';
 [['kept',n.kept],['chunked',n.chunked.map(x=>({name:x}))],['merged',n.merged],['pruned',n.pruned],['refused',n.refused]].forEach(([k,a])=>a.forEach(x=>{
  const tr=el('tr');tr.appendChild(el('td','',k));tr.appendChild(el('td','',x.name));tr.appendChild(el('td','',x.why||x.doc||x.origin||''));t.appendChild(tr)}));
 v.appendChild(t);return v}
function libView(lib){const v=el('div');const t=el('table');t.innerHTML='<tr><th>tool</th><th>uses</th><th>born</th><th>origin</th><th>source</th></tr>';
 lib.slice().sort((a,b)=>b.uses-a.uses).forEach(x=>{const tr=el('tr');tr.appendChild(el('td','',x.name+'\n'));tr.lastChild.appendChild(el('div','small',x.doc));
  tr.appendChild(el('td','',x.uses));tr.appendChild(el('td','','day '+x.born));tr.appendChild(el('td','small',x.origin));const td=el('td');td.appendChild(el('pre','',x.src));tr.appendChild(td);t.appendChild(tr)});
 v.appendChild(t);return v}
function show(k){document.querySelectorAll('.tabs button').forEach(b=>b.classList.toggle('on',b.dataset.k===k));const v=document.getElementById('view');v.innerHTML='';
 if(k==='exam'){const e=R.exam;v.appendChild(el('p','small',`Exam: creature right ${e.sum_creature.right} at ${e.sum_creature.tokens} tok/puzzle (reflex ${e.sum_creature.reflex}); twin right ${e.sum_twin.right} at ${e.sum_twin.tokens} tok/puzzle.`));
  const dt=el('table');dt.innerHTML='<tr><th>tool</th><th>exam wins that depended on it</th></tr>'+Object.entries(e.depends).sort((a,b)=>b[1].length-a[1].length).map(([t,ids])=>`<tr><td>${t}</td><td>${ids.length}: ${ids.join(' ')}</td></tr>`).join('');v.appendChild(dt);v.appendChild(el('p'));
  v.appendChild(cards(e.creature,e.twin))}
 else if(k==='lib'){v.appendChild(libView(R.days[R.days.length-1].library))}
 else{const d=R.days[+k];v.appendChild(nightView(d));v.appendChild(el('p'));v.appendChild(cards(d.creature,d.twin))}}
const s=R.settings;document.getElementById('sub').textContent=`${R.thinker} · ${R.days.length} days × ${s.per_day} puzzles · k=${s.k} samples · ${R.minutes} min`+(s.mock?' · MOCK THINKER: plumbing only, not a result':'');
const ch=document.getElementById('charts');
ch.appendChild(chart('right on held-back inputs',[{n:'creature',c:'#4a9cf7',v:R.days.map(d=>d.sum_creature.right)},{n:'twin',c:'#e0a03a',v:R.days.map(d=>d.sum_twin.right)}],1));
const mt=Math.max(1,...R.days.map(d=>Math.max(d.sum_creature.tokens,d.sum_twin.tokens)));
ch.appendChild(chart('Qwen tokens per puzzle',[{n:'creature',c:'#4a9cf7',v:R.days.map(d=>d.sum_creature.tokens)},{n:'twin',c:'#e0a03a',v:R.days.map(d=>d.sum_twin.tokens)}],mt));
const ml=Math.max(1,...R.days.map(d=>d.library.length));
ch.appendChild(chart('library size after each night / puzzles solved by reflex',[{n:'tools',c:'#7bd88f',v:R.days.map(d=>d.library.length)},{n:'reflex solves',c:'#c678dd',v:R.days.map(d=>d.sum_creature.reflex)}],Math.max(ml,...R.days.map(d=>d.sum_creature.reflex))));
const tabs=document.getElementById('tabs');R.days.forEach((d,i)=>{const b=el('button','',`day ${d.day}`);b.dataset.k=''+i;b.onclick=()=>show(''+i);tabs.appendChild(b)});
if(R.exam){const b=el('button','','exam');b.dataset.k='exam';b.onclick=()=>show('exam');tabs.appendChild(b)}
const lb=el('button','','library');lb.dataset.k='lib';lb.onclick=()=>show('lib');tabs.appendChild(lb);
show(R.exam?'exam':''+(R.days.length-1));
</script></body></html>
"""
