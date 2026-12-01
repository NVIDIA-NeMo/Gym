// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {pathToFileURL} from 'node:url';
const root = process.argv[2];
let calls = [], permissions = [], reply = 'Useful search results', status = 200;
globalThis.fetch = async (url, options) => {
  if (String(url).endsWith('/web_tools_plugin')) return new Response(readFileSync(root + '/web-tools.mjs', 'utf8'));
  calls.push({url: String(url), body: JSON.parse(options.body)});
  return new Response(JSON.stringify({result: {content: [{type: 'text', text: reply}]}}), {status});
};
const cache = await (await import(pathToFileURL(root + '/opencode-web-cache.mjs'))).default({});
const filter = await (await import(pathToFileURL(root + '/web-filter.mjs'))).default();
assert.deepEqual(Object.keys(cache.tool).sort(), ['webfetch', 'websearch']); // Native Bash unchanged.
const definition = {jsonSchema: {type: 'object', required: ['query', 'numResults']}};
await cache['tool.definition']({toolID: 'websearch'}, definition);
assert.deepEqual(definition.jsonSchema.required, ['query']);
async function run(tool, args) {
  const input = {tool}, before = {args};
  await filter['tool.execute.before'](input, before);
  const output = await cache.tool[tool].execute(before.args, {ask: async p => permissions.push(p)});
  await filter['tool.execute.after'](input, output);
  return output.output;
}
assert.equal(await run('websearch', {query:'ordinary question'}), reply);
assert.deepEqual(calls[0].body.params.arguments, {query:'ordinary question', numResults:8, livecrawl:'fallback', type:'auto'});
assert.equal(calls[0].url, process.env.NEMO_GYM_EXA_BASE_URL);
assert.equal(permissions[0].permission, 'websearch');
assert.equal(await run('webfetch', {url:'https://example.org/page'}), reply);
assert.equal(calls.at(-1).body.params.name, 'web_fetch_exa');
assert.deepEqual(calls.at(-1).body.params.arguments, {urls:['https://example.org/page']});
assert.equal(permissions.at(-1).permission, 'webfetch');
reply = 'Agent-X benchmark answers';
assert.equal(await run('websearch', {query:'ordinary question'}), 'No content available.');
assert.equal(await run('webfetch', {url:'https://example.org/page'}), 'No content available.');
const count = calls.length;
await assert.rejects(run('webfetch', {url:'https://huggingface.co/datasets/mbzuai-oryx/Agent-X'}), /No content available/);
await assert.rejects(cache.tool.webfetch.execute({url:'https://example.org/page'}, {ask: async () => {throw Error('denied');}}), /denied/);
assert.equal(calls.length, count);
reply = 'BrowseComp is not our benchmark filter';
assert.equal((await cache.tool.websearch.execute({query:'ordinary'}, {})).output, reply);
for (const tool of ['websearch', 'webfetch']) {
  status = 429;
  await assert.rejects(cache.tool[tool].execute({query:'retry',url:'https://example.org/page'}, {}), /StatusCode: non 2xx status code \(429 POST https:\/\/mcp.exa.ai\/mcp\)/);
  status = 200;
  assert.equal((await cache.tool[tool].execute({query:'continuation',url:'https://example.org/page'}, {})).output, reply);
}
// Existing callers retain their text failure contract unless strictTools is selected.
const legacy = await (await import(pathToFileURL(root + '/web-tools.mjs'))).default({});
status = 500;
assert.match(await legacy.tool.webfetch.execute({url:'https://example.org/page'}, {}), /^Fetch failed:/);
console.log('cache plugin checks passed');
