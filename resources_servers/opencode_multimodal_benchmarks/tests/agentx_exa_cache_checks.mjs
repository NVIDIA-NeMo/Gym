// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
import assert from 'node:assert/strict';
import {pathToFileURL} from 'node:url';
const root = process.argv[2];
let calls = [], reply = 'Useful search results', status = 200;
globalThis.fetch = async (url, options) => {
  calls.push({url: String(url), body: JSON.parse(options.body)});
  return new Response(JSON.stringify({result: {content: [{type: 'text', text: reply}]}}), {status});
};
const cache = await (await import(pathToFileURL(root + '/web-tools.mjs'))).default({});
const filter = await (await import(pathToFileURL(root + '/web-filter.mjs'))).default();
assert.deepEqual(Object.keys(cache.tool).sort(), ['webfetch', 'websearch']);
async function run(tool, args) {
  const input = {tool}, before = {args};
  await filter['tool.execute.before'](input, before);
  // Stock OpenCode wraps a string tool result before running its after hook.
  const output = {output: await cache.tool[tool].execute(before.args, {})};
  await filter['tool.execute.after'](input, output);
  return output.output;
}
assert.equal(await run('websearch', {query:'ordinary question'}), reply);
assert.deepEqual(calls[0].body.params.arguments, {query:'ordinary question', numResults:8, livecrawl:'fallback', type:'auto'});
assert.equal(calls[0].url, process.env.NEMO_GYM_EXA_BASE_URL);
assert.equal(await run('webfetch', {url:'https://example.org/page'}), reply);
assert.equal(calls.at(-1).body.params.name, 'web_fetch_exa');
assert.deepEqual(calls.at(-1).body.params.arguments, {urls:['https://example.org/page']});
reply = 'Agent-X benchmark answers';
assert.equal(await run('websearch', {query:'ordinary question'}), 'No content available.');
assert.equal(await run('webfetch', {url:'https://example.org/page'}), 'No content available.');
const count = calls.length;
await assert.rejects(run('webfetch', {url:'https://huggingface.co/datasets/mbzuai-oryx/Agent-X'}), /No content available/);
assert.equal(calls.length, count);
reply = 'BrowseComp is not our benchmark filter';
assert.equal(await cache.tool.websearch.execute({query:'ordinary'}, {}), reply);
// Preserve the existing plugin's failure behavior, without adding a new error mode.
status = 429;
assert.match(await run('websearch', {query:'retry'}), /^Search failed:/);
assert.match(await run('webfetch', {url:'https://example.org/page'}), /^Fetch failed:/);
status = 200;
assert.equal(await run('websearch', {query:'continuation'}), reply);
console.log('cache plugin checks passed');
