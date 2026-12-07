"""Self-contained read-only artifact viewer. No server, credentials, or network calls."""

import json
from pathlib import Path

HTML = r"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src data:; connect-src 'none'">
<title>V7 repetition and RPC results</title><style>
body{font:15px system-ui;background:#f3f6fa;color:#152640;margin:28px}h1{font-size:27px}section{background:white;padding:20px;border-radius:12px;margin:18px 0;overflow:auto}label{display:inline-block;margin:6px}select{padding:7px;max-width:240px}table{border-collapse:collapse;width:100%;font-size:13px}th,td{padding:9px;border-bottom:1px solid #dde3ed;text-align:left;white-space:nowrap}th{background:#eef3fa;position:sticky;top:0}.note{color:#465970;line-height:1.6}canvas{width:100%;height:300px}button{padding:8px}#coverage{font-size:20px}pre{white-space:pre-wrap}
</style><h1>V7 repetition and RPC comparison</h1>
<p class="note">Offline saved results. No blockchain connections. Filter to one seed to inspect repeat variation. Historical runs are excluded. Selected campaigns may contain overlapping unstarted plans; campaign and protocol groups remain separate. Provider differences are associations, not proof of causation.</p>
<section id="filters"></section><section><div id="coverage"></div><p id="models"></p></section>
<section><h2>Individual observations</h2><label>Metric <select id="metric"><option>total_runtime_seconds</option><option>receipt_wait_union_seconds</option><option>fee_base_units</option><option>rpc_backoff_seconds</option><option>rpc_errors</option><option>rpc_request_mean_seconds</option><option>validation_accuracy</option><option>validation_f1_macro</option><option>validation_f1_weighted</option><option>best_round</option><option>completed_rounds</option></select></label><canvas id="plot"></canvas><p id="plotnote" class="note"></p></section>
<section><h2>Within-seed statistics and uncertainty</h2><p class="note">These rows never pool different seeds. Statistics use all planned repeats for the selected campaign/network/RPC/seed; repetition and status filters affect observation views only. Variance is sample variance. Intervals and practical assessments are exploratory when samples are small.</p><div id="stats"></div></section>
<section><h2>Matched RPC differences</h2><p class="note">A minus B, matched by seed and planned time block. Completed pairs only; inspect failed attempts separately.</p><div id="paired"></div></section>
<section><h2>Round timeline and phase measurements</h2><select id="timelineAttempt"></select><canvas id="timelinePlot"></canvas><p class="note">Blue: total round time. Orange: fit and central validation time, included within total. These are not additive.</p><div id="phaseTable"></div><h3>RPC methods in this attempt</h3><div id="methodTable"></div></section><section><h2>Attempt details and timing</h2><div id="attempts"></div></section>
<section><h2>Receipt and finality coverage</h2><p class="note">Finality values are observation upper bounds. Unsupported or expired observations are unavailable, not zero.</p><div id="finalityTable"></div></section><section><h2>Partial round checkpoints</h2><p class="note">Incomplete phases are not completed rounds. Partial models are not final results.</p><div id="partialTable"></div></section><section><h2>Failure and variation evidence</h2><div id="diagnostics"></div></section>
<section><h2>Frozen practical criteria</h2><pre id="policy"></pre><p class="note">See report.md for assumptions. Observed partial runtimes are censored, not completed times. Fees are test-token base units; do not compare different currencies directly. Phase timings overlap; non-receipt time is not pure training compute. No p95/p99 estimates are inferred from a handful of runs.</p></section>
<script id="dataset" type="application/json">__DATA__</script><script>
const data=JSON.parse(document.getElementById('dataset').textContent),filters={};
function attemptKey(r){return JSON.stringify([r.campaign_id,r.attempt_id])}
const fields=['campaign_id','network','rpc_profile','seed','repeat','status'];
for(const f of fields){let label=document.createElement('label');label.textContent=f+' ';let s=document.createElement('select');let all=document.createElement('option');all.value='';all.textContent='All';s.append(all);for(const v of [...new Set(data.attempts.map(r=>String(r[f])))].sort()){let o=document.createElement('option');o.value=v;o.textContent=v;s.append(o)}s.onchange=render;label.append(s);document.getElementById('filters').append(label);filters[f]=s}
function selected(r,skip=[]){return fields.every(k=>skip.includes(k)||!filters[k].value||String(r[k])===filters[k].value)}
function table(id,rows,cols){const box=document.getElementById(id);box.replaceChildren();let t=document.createElement('table'),head=document.createElement('tr');for(let c of cols){let th=document.createElement('th');th.textContent=c;head.append(th)}t.append(head);for(let r of rows){let tr=document.createElement('tr');for(let c of cols){let td=document.createElement('td'),v=r[c];td.textContent=v===null||v===undefined?'unavailable':typeof v==='object'?JSON.stringify(v):String(v);tr.append(td)}t.append(tr)}box.append(t)}
function render(){let rows=data.attempts.filter(r=>selected(r)),done=rows.filter(r=>r.status==='completed');document.getElementById('coverage').textContent=`${rows.length} scheduled • ${done.length} completed • ${rows.filter(r=>r.status==='failed_reconciled').length} failed/reconciled • ${rows.filter(r=>r.status==='unresolved').length} unresolved`;
document.getElementById('models').textContent=`Full-run model equivalence confirmed (two-round smoke runs do not establish equivalence): ${done.filter(r=>r.model_exact).length}/${done.length} completed attempts`;
let metric=document.getElementById('metric').value;
table('attempts',rows,['campaign_id','attempt_id','network','stage','protocol_hash','rpc_profile','seed','repeat','status','total_runtime_seconds','observed_attempt_seconds','runtime_censored','receipt_wait_union_seconds','non_receipt_wait_seconds','partial_training_wall_seconds','fully_closed_rounds_before_failure','last_observed_round','fee_base_units','rpc_requests','rpc_errors','rpc_backoff_seconds','best_round','completed_rounds','model_exact']);
table('stats',(filters.campaign_id.value?data.fragment_summaries:data.summaries).filter(r=>selected(r,['repeat','status'])&&r.metric===metric),['study_id','protocol_hash','rpc_profile','seed','metric','n','mean','median','sample_variance','sample_sd','cv','ci_low','ci_high','success_rate','success_ci_low','success_ci_high','variation_assessment']);
table('paired',(filters.campaign_id.value?data.fragment_pairs:data.paired).filter(r=>selected(r,['repeat','status','rpc_profile'])&&r.metric===metric&&(!filters.rpc_profile.value||[r.provider_a,r.provider_b].includes(filters.rpc_profile.value))),['network','seed','provider_a','provider_b','metric','n','mean','ci_low','ci_high']);
table('finalityTable',rows,['campaign_id','rpc_profile','status','transactions','finality_observed_transactions','finality_unavailable_transactions','finality_unavailable_reasons']);
const ids=new Set(rows.map(attemptKey));let ta=document.getElementById('timelineAttempt'),old=ta.value;ta.replaceChildren();for(let id of ids){let o=document.createElement('option');o.value=id;o.textContent=JSON.parse(id).join(' / ');ta.append(o)}if(ids.has(old))ta.value=old;drawTimeline();table('diagnostics',data.diagnostics.filter(r=>ids.has(attemptKey(r))),['campaign_id','attempt_id','status','failure_category','failure_explanation','failure_evidence_level','observed','supported_association','unknown']);
table('partialTable',(data.partial_rounds||[]).filter(r=>ids.has(attemptKey(r))),['campaign_id','attempt_id','round','status','phase','error_type','fit_and_central_validation_seconds','total_round_seconds']);
document.getElementById('policy').textContent=JSON.stringify(data.policy,null,2);
let canvas=document.getElementById('plot'),ctx=canvas.getContext('2d');canvas.width=Math.max(600,canvas.clientWidth);canvas.height=300;ctx.clearRect(0,0,canvas.width,300);
let points=rows.filter(r=>r[metric]!==null&&r[metric]!==undefined&&Number.isFinite(Number(r[metric])));
let note=document.getElementById('plotnote');if(metric==='fee_base_units'&&new Set(points.map(r=>r.network)).size>1){note.textContent='Select one network before plotting fees: currencies differ.';return}
note.textContent='Each point is one saved observation; colour identifies seed. Failed completion runtimes are not imputed. Use the table for exact values.';
if(!points.length){note.textContent='No measurements available for this selection.';return}
let max=Math.max(...points.map(r=>Number(r[metric])),1),groups=[...new Set(points.map(r=>r.rpc_profile))].sort(),colors=['#1268ac','#be522a','#238265','#8450a8','#a77e09'];
ctx.font='12px system-ui';ctx.fillStyle='#34445a';ctx.fillText('max '+max.toPrecision(5),5,15);ctx.beginPath();ctx.moveTo(50,20);ctx.lineTo(50,255);ctx.lineTo(canvas.width-10,255);ctx.stroke();
for(let r of points){let x=65+(groups.indexOf(r.rpc_profile)+.5)*(canvas.width-100)/groups.length+(Number(r.repeat)%5-2)*5,y=250-220*Number(r[metric])/max;ctx.fillStyle=colors[[42,123,2026,777,1001].indexOf(Number(r.seed))%5]||'#333';ctx.beginPath();ctx.arc(x,y,4,0,Math.PI*2);ctx.fill()}
ctx.fillStyle='#34445a';groups.forEach((p,i)=>ctx.fillText(p,55+i*(canvas.width-100)/groups.length,280));}
function drawTimeline(){let id=document.getElementById('timelineAttempt').value;table('methodTable',(data.rpc_methods||[]).filter(r=>attemptKey(r)===id),['method','requests','errors','mean_seconds','backoff_seconds']);let rr=(data.timeline||[]).filter(r=>attemptKey(r)===id).sort((a,b)=>a.round-b.round);table('phaseTable',(data.phase_summary||[]).filter(r=>attemptKey(r)===id),['kind','calls','inclusive_elapsed_sum_seconds','union_seconds','definition']);let c=document.getElementById('timelinePlot'),x=c.getContext('2d');c.width=Math.max(600,c.clientWidth);c.height=300;x.clearRect(0,0,c.width,c.height);if(!rr.length){x.fillText('No completed round measurements available',20,30);return}let max=Math.max(...rr.map(r=>r.total_round_seconds||0),1);for(let [field,color] of [['total_round_seconds','#1268ac'],['fit_and_central_validation_seconds','#be522a']]){x.strokeStyle=color;x.beginPath();rr.forEach((r,i)=>{if(r[field]===null||r[field]===undefined){x.stroke();x.beginPath();return}let px=40+i*(c.width-70)/Math.max(1,rr.length-1),py=260-220*r[field]/max;if(i===0)x.moveTo(px,py);else x.lineTo(px,py)});x.stroke()}x.fillStyle='#34445a';x.fillText('Round 1 to '+rr[rr.length-1].round+'; max '+max.toFixed(2)+' seconds',20,285)}
document.getElementById('timelineAttempt').onchange=drawTimeline;
document.getElementById('metric').onchange=render;window.onresize=render;render();
</script></html>"""


def build(folder):
    folder = Path(folder)
    payload = json.dumps(
        json.loads((folder / "dashboard_data.json").read_text(encoding="utf-8")),
        allow_nan=False,
    )
    payload = (
        payload.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    )
    (folder / "dashboard.html").write_text(
        HTML.replace("__DATA__", payload), encoding="utf-8"
    )
