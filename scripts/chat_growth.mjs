#!/usr/bin/env node
// What each turn of a growing chat costs: the whole history with prompt caching, OpenClaw's defaults and compache.
//   node scripts/chat_growth.mjs --json docs/assets/data/chat-growth.json
// A retrieval-heavy chat of a fixed number of turns on the calculator's cost model: the mean over the modeled
// chats of everything a turn was billed, pings, fetch-backs and summaries included. scripts/figures.py draws it.
import {writeFileSync} from 'node:fs';
import {parseArgs} from 'node:util';
import {configure, fitPolicy, generateWorkload, runArm} from '../site/engine.mjs';
import {comparisons} from '../site/baselines.mjs';
import {applyPreset, presets} from '../site/models.mjs';

const {values: args} = parseArgs({options: {json: {type: 'string'}, model: {type: 'string', default: 'sonnet'}, turns: {type: 'string', default: '30'}}});
const turns = Number(args.turns);
const config = configure(applyPreset({lengthDistribution: 'fixed', plannedTurns: turns, plannedTurnsP95: turns, continuationProbability: 1, maxTurns: turns}, args.model));
// The policy is fitted on one set of chats and every side is priced on the next seed's set, as the calculator does.
const fit = fitPolicy(generateWorkload(config), config), priced = generateWorkload({...config, seed: config.seed + 1});
const rules = id => comparisons(config).find(side => side.id === id).rules;
const sides = [
  ['everything', 'Whole history with prompt caching', {kind: 'rules', rules: rules('everything')}],
  ['openclaw', "OpenClaw's defaults", {kind: 'rules', rules: rules('openclaw')}],
  ['compache', 'compache', {kind: 'compache', policy: fit.chosen.policy}]
];
const rows = sides.map(([id, name, strategy]) => {
  const arm = runArm(priced, config, strategy, {collectDecisions: false});
  if (!arm.complete) throw new Error(id + ' did not finish every chat');
  const perTurn = new Array(turns).fill(0);
  for (const call of arm.ledger) perTurn[call.turn] += call.cost / priced.threads.length;
  return {id, name, per_turn: perTurn.map(cost => Number(cost.toFixed(6))), total: Number(perTurn.reduce((a, b) => a + b, 0).toFixed(4))};
});
const data = {model: presets[args.model].name, turns, chats: priced.threads.length, retrieved_tokens: config.tokenMedian, away_minutes: config.gapMedianMinutes, policy: fit.chosen.policy, sides: rows};
for (const row of rows) console.log(row.name + ': $' + row.total.toFixed(2) + ' for the chat, $' + row.per_turn[0].toFixed(2) + ' on the first turn, $' + row.per_turn.at(-1).toFixed(2) + ' on the last');
if (args.json) { writeFileSync(args.json, JSON.stringify(data, null, 1) + '\n'); console.log('wrote ' + args.json); }
