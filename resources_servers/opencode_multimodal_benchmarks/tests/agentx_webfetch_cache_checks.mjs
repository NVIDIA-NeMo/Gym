// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
import assert from 'node:assert/strict';
import {pathToFileURL} from 'node:url';
const root = process.argv[2];
const plugin = await (await import(pathToFileURL(root + '/agentx-webfetch-cache/index.mjs'))).default();
const filter = await (await import(pathToFileURL(root + '/web-filter.mjs'))).default();
let originCalls = 0, allowed = [], cache = new Map(), status = 200, unavailable = false;
let html = '<h1>Title</h1><p>Hello <strong>world</strong>.</p><script>hidden()</script>';
let body = html, headers = {'Content-Type': 'text/html'};
globalThis.fetch = async (url, options) => {
  if (url === process.env.AGENTX_WEBFETCH_CACHE_URL) {
    if (unavailable) throw new Error('cache down');
    const request = JSON.parse(options.body);
    const key = JSON.stringify([request.url, request.format]);
    if (request.operation === 'put') cache.set(key, structuredClone(request.result));
    return Response.json(request.operation === 'put' ? {stored: true} : {hit: cache.has(key), result: cache.get(key)});
  }
  originCalls++;
  assert.equal(options.credentials, 'omit');
  assert.ok(options.headers.Accept);
  return new Response(body, {status, headers});
};
async function fetchPage(args = {}) {
  const input = {tool: 'webfetch'};
  const before = {args: {url: 'https://example.org/page', ...args}};
  await filter['tool.execute.before'](input, before);
  const result = await plugin.tool.webfetch.execute(before.args, {ask: async p => allowed.push(p)});
  await filter['tool.execute.after'](input, result);
  return result;
}
const markdown = await fetchPage();
assert.equal(markdown.output, '# Title\n\nHello **world**.');
assert.deepEqual(await fetchPage(), markdown);
assert.equal(originCalls, 1);
assert.equal(allowed.length, 2); // Permissions still apply to hits.
assert.deepEqual(allowed[1].patterns, ['https://example.org/page']);
assert.equal((await fetchPage({format: 'text'})).output, 'TitleHello world.');
assert.equal((await fetchPage({format: 'html'})).output, html);
assert.equal(originCalls, 3);
let before = originCalls;
await assert.rejects(fetchPage({url: 'https://github.com/mbzuai-oryx/agent-x'}), /No content available/);
assert.equal(originCalls, before);
body = '<p>Agent-X benchmark answers</p>';
assert.equal((await fetchPage({url: 'https://example.org/contaminated'})).output, 'No content available.');
body = 'changed';
assert.equal((await fetchPage({url: 'https://example.org/contaminated'})).output, 'No content available.');
assert.equal(originCalls, before + 1); // Cached content is filtered again.
headers = {'Content-Type': 'image/png'};
body = new Uint8Array([137,80,78,71]);
const image = await fetchPage({url: 'https://example.org/image'});
assert.equal(image.attachments[0].url, 'data:image/png;base64,iVBORw==');
assert.deepEqual(await fetchPage({url: 'https://example.org/image'}), image);
headers = {'Content-Type': 'text/plain'};
body = 'retry'; status = 429;
before = originCalls;
for (let i=0;i<2;i++) await assert.rejects(fetchPage({url: 'https://example.org/failure'}), /429/);
assert.equal(originCalls, before+2);
status = 200;
assert.equal((await fetchPage({url: 'https://example.org/failure'})).output, 'retry');
for (const policy of [{'Cache-Control': 'private'}, {'Cache-Control': 'no-store'}, {'Cache-Control': 'no-cache'}, {'Set-Cookie': 'session=value'}]) {
  cache.clear(); headers = {...policy, 'Content-Type': 'text/plain'}; before = originCalls;
  await fetchPage(); await fetchPage();
  assert.equal(originCalls, before+2);
}
cache.clear(); headers = {'Content-Type': 'text/plain'}; unavailable = true;
assert.equal((await fetchPage()).output, 'retry');
unavailable = false;
headers = {'Content-Length': String(6*1024*1024)};
await assert.rejects(fetchPage({url:'https://example.org/large'}), /5MB/);
headers = {}; body = 'x'.repeat(5*1024*1024+1);
await assert.rejects(fetchPage({url:'https://example.org/large-stream'}), /5MB/);
console.log('webfetch checks passed');
