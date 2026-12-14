import test from 'node:test';
import assert from 'node:assert/strict';
import {contextSeries,coverage,ticks,windowReach} from './charts.mjs';
import {simulate} from './engine.mjs';
import {applyPreset} from './models.mjs';
const row=(thread,turn,inputTokens,admitted=true)=>({thread,turn,inputTokens,cachedTokens:0,admitted,role:'answer'});
test('chart axes terminate for unavailable forecasts and have a usable range at zero cost', () => {
  for (const bound of [NaN, Infinity, -Infinity]) assert.deepEqual(ticks(0, bound).values, [0, 1]);
  assert.deepEqual(ticks(0, 0).values, [0, .25, .5, .75, 1]);
  assert.deepEqual(ticks(-.31, .45, 4).values, [-.4, -.2, 0, .2, .4, .6]);
});
test('context average uses the same surviving cohort, without zero-padding ended threads',()=>{
 const r={compache:{ledger:[row('a',0,10),row('b',0,30),row('a',1,50),row('b',1,99,false)]},baseline:{arm:{ledger:[row('a',0,20),row('b',0,40),row('a',1,70),row('b',1,90)]}}};
 const [a,b]=contextSeries(r);assert.deepEqual(a.map(x=>[x.turn,x.count,x.inputTokens]),[[0,2,20],[1,1,50]]);assert.deepEqual(b.map(x=>[x.count,x.inputTokens]),[[2,30],[1,70]]);
 assert.equal(contextSeries(r,'b')[0].length,1);
});
test('when half the turns retrieve, the policy panel shows the share of needed retrieved text that was priced',()=>{
 // Every return finds the cache expired, so each turn cuts to the window: what the window keeps is what the arm kept.
 const r=simulate(applyPreset({threads:20,plannedTurns:12,plannedTurnsP95:24,retrievalShare:.5,gapMedianMinutes:30,gapP95Minutes:30,policy:{retrieved:1}},'sonnet'));
 assert.ok(r.compache.compactions>0);
 assert.ok(Math.abs(coverage(r,'retrieval')-r.compache.retention.byKind.retrieval.expected)<1e-9);
 assert.equal(coverage(r,'input'),1);
 // A window of turns that retrieved reaches back twice as many turns when half of them do.
 assert.equal(windowReach(r.config,'retrieval',3),6);assert.equal(windowReach(r.config,'input',3),3);assert.equal(windowReach(r.config,'retrieval',null),null);
});
