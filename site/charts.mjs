import {WINDOW,needLaw,scoreWindow} from './engine.mjs';

// Rounded tick values covering the plotted range. Bound the loop even for an unpriceable forecast.
export function ticks(lo, hi, count = 4) {
  if (!Number.isFinite(lo) || !Number.isFinite(hi)) return {step: 1, values: [0, 1], digits: 0};
  if (hi === lo) hi = lo + 1;
  const raw = (hi - lo) / count, mag = 10 ** Math.floor(Math.log10(raw)), norm = raw / mag;
  const step = (norm <= 1 ? 1 : norm <= 2 ? 2 : norm <= 2.5 ? 2.5 : norm <= 5 ? 5 : 10) * mag;
  const first = Math.floor(lo / step + 1e-9), values = [];
  for (let offset = 0; offset <= count + 2; offset++) {
    const value = Number(((first + offset) * step).toPrecision(12));
    values.push(value);
    if (value >= hi - step * 1e-9) break;
  }
  let digits = 0;
  while (digits < 6 && Math.abs(step * 10 ** digits - Math.round(step * 10 ** digits)) > 1e-9) digits++;
  return {step, values, digits};
}

// Plot the same surviving cohort in both arms at each turn. Ended or failed
// threads are not padded with zero tokens, and late-turn sample sizes are exposed.
export function contextSeries(result,threadId='average') {
  const answerRows=arm=>arm.ledger.filter(r=>r.role==='answer'&&r.admitted&&(threadId==='average'||r.thread===threadId));
  const a=answerRows(result.compache),b=answerRows(result.baseline.arm),key=r=>`${r.thread}:${r.turn}`;
  const bKeys=new Set(b.map(key)),aKeys=new Set(a.map(key));
  const matched=[a.filter(r=>bKeys.has(key(r))),b.filter(r=>aKeys.has(key(r)))];
  return matched.map(rows=>{
    const grouped=new Map();
    for(const row of rows){const group=grouped.get(row.turn)||[];group.push(row);grouped.set(row.turn,group);}
    return [...grouped.entries()].sort(([a],[b])=>a-b).map(([turn,group])=>({turn,count:group.length,inputTokens:group.reduce((n,r)=>n+r.inputTokens,0)/group.length,cachedTokens:group.reduce((n,r)=>n+r.cachedTokens,0)/group.length}));
  });
}

// How many turns back a kind's window reaches. The window on retrieved text counts turns that retrieved, so when only a
// share of turns retrieve it reaches that much further back, in expectation.
export function windowReach(config,kind,window) {
  const share=kind==='retrieval' && config.retrievalShare>0?config.retrievalShare:1;
  return window===null?null:window/share;
}

// What one kind's window keeps of what later turns need of it, over the priced threads, scored as the fit scores a cut.
export function coverage(result,kind) {
  const c=result.config,threads=result.workload.threads,law=needLaw(c,kind,Math.max(c.maxTurns,...threads.map(t=>t.turns.length)));
  const {held,needed}=scoreWindow(threads,c,kind,result.policy[WINDOW[kind]],law);
  return needed?held/needed:1;
}
