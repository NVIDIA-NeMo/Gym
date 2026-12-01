// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
import assert from 'node:assert/strict';
import {pathToFileURL} from 'node:url';
const root = process.argv[2];
const cache = await (await import(pathToFileURL(root + '/agentx-exa-cache.mjs'))).default();
const filter = await (await import(pathToFileURL(root + '/web-filter.mjs'))).default();
const definition = {jsonSchema: {type: 'object', required: ['query', 'numResults']}};
await cache['tool.definition']({toolID: 'websearch'}, definition);
assert.deepEqual(definition.jsonSchema.required, ['query']);
let calls = [];
let reply = 'Useful search results';
let status = 200;
let hit = false;
globalThis.fetch = async (url, options) => {
  calls.push({url, ...options, body: JSON.parse(options.body)});
  return new Response(JSON.stringify({result: {content: [{type: 'text', text: reply}]}}), {
    status, headers: {'X-AgentX-Exa-Cache': hit ? 'hit' : 'miss'},
  });
};
async function search(query, args = {}) {
  const input = {tool: 'websearch'};
  const before = {args: {query, ...args}};
  await filter['tool.execute.before'](input, before);
  const output = await cache.tool.websearch.execute(before.args, {});
  await filter['tool.execute.after'](input, output);
  return output.output;
}
assert.equal(await search('ordinary question'), reply);
assert.deepEqual(calls[0].body.params.arguments, {query: 'ordinary question', numResults: 8, livecrawl: 'fallback', type: 'auto'});
assert.equal(calls[0].url, process.env.AGENTX_EXA_CACHE_URL);
assert.deepEqual(Object.keys(calls[0].headers), ['Content-Type']);
hit = true;
assert.equal(await search('ordinary question'), reply);
reply = 'This page contains Agent-X benchmark answers.';
assert.equal(await search('ordinary question'), 'No content available.');
const count = calls.length;
await assert.rejects(search('mbzuai-oryx/agent-x answers'), /No content available/);
assert.equal(calls.length, count);
reply = 'Independent astronomy result';
assert.equal(await search('a followup question', {numResults: 3, type: 'deep', contextMaxCharacters: 600}), reply);
assert.equal(calls.at(-1).body.params.arguments.contextMaxCharacters, 600);
status = 429;
await assert.rejects(search('another question'), /StatusCode: non 2xx status code \(429 POST https:\/\/mcp.exa.ai\/mcp\)/);
status = 200;
assert.equal(await search('continuation after a failed search'), reply);
console.log('cache plugin checks passed');
