// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
import assert from 'node:assert/strict';
import {pathToFileURL} from 'node:url';
const root = process.argv[2];
const createPlugin = (await import(pathToFileURL(root + '/agentx-webfetch-cache/index.mjs'))).default;
process.env.AGENTX_WEBFETCH_CACHE_TTL_SECONDS = '60';
const plugin = await createPlugin();
const filter = await (await import(pathToFileURL(root + '/web-filter.mjs'))).default();
let originCalls = 0, allowed = [], status = 200;
const html = '<h1>Title</h1><p>Hello <strong>world</strong>.</p><script>hidden()</script>';
let body = html, headers = {'Content-Type': 'text/html'}, redirect = false;
globalThis.fetch = async (url, options) => {
  originCalls++;
  assert.equal(options.method, undefined); // No cache GET/PUT endpoint calls; only direct origin GETs.
  assert.equal(options.credentials, 'omit');
  assert.ok(options.headers.Accept);
  const response = new Response(body, {status, headers});
  if (redirect) {
    Object.defineProperty(response, 'url', {value: 'http://127.0.0.1:8080/state'});
    Object.defineProperty(response, 'redirected', {value: true});
  }
  return response;
};
async function fetchPage(args = {}, sessionID = 'session-A', instance = plugin) {
  const input = {tool: 'webfetch'};
  const before = {args: {url: 'https://example.org/page', ...args}};
  await filter['tool.execute.before'](input, before);
  const result = await instance.tool.webfetch.execute(before.args, {sessionID, ask: async p => allowed.push(p)});
  await filter['tool.execute.after'](input, result);
  return result;
}
const markdown = await fetchPage();
assert.equal(markdown.output, '# Title\n\nHello **world**.');
assert.deepEqual(await fetchPage(), markdown);
assert.equal(originCalls, 1);
assert.equal(allowed.length, 2); // Permissions still apply to hits.
assert.deepEqual(allowed[1].patterns, ['https://example.org/page']);
await assert.rejects(plugin.tool.webfetch.execute({url: 'https://example.org/page'}, {
  sessionID: 'session-A', ask: async () => { throw new Error('permission denied'); },
}), /permission denied/);
assert.equal(originCalls, 1);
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
image.attachments[0].url = 'modified caller copy';
assert.equal((await fetchPage({url: 'https://example.org/image'})).attachments[0].url, 'data:image/png;base64,iVBORw==');

// The same local URL (or a public URL redirecting to it) belongs to different network contexts.
for (const url of ['http://127.0.0.1:8080/state', 'https://example.org/redirect-to-local']) {
  redirect = url.startsWith('https:');
  for (const type of ['text/plain', 'image/png']) {
    await plugin.dispose();
    headers = {'Content-Type': type};
    body = 'sandbox A';
    const a = await fetchPage({url}, 'session-A');
    // Tool arguments cannot select another session or inject its cache entry.
    a.output = 'forged result';
    body = 'sandbox B';
    const b = await fetchPage({url, sessionID: 'session-A', result: a}, 'session-B');
    before = originCalls;
    const againA = await fetchPage({url}, 'session-A');
    assert.equal(originCalls, before);
    if (type === 'text/plain') {
      assert.equal(b.output, 'sandbox B');
      assert.equal(againA.output, 'sandbox A');
    } else {
      assert.equal(b.attachments[0].url, 'data:image/png;base64,' + Buffer.from('sandbox B').toString('base64'));
      assert.equal(againA.attachments[0].url, 'data:image/png;base64,' + Buffer.from('sandbox A').toString('base64'));
    }
  }
}
redirect = false;
headers = {'Content-Type': 'text/plain'};
await plugin.dispose();
body = 'first';
await fetchPage();
body = 'new process';
assert.equal((await fetchPage({}, 'session-A', await createPlugin())).output, 'new process');
assert.equal((await fetchPage()).output, 'first');
// Without an OpenCode session identity, fetch normally without any reuse.
before = originCalls;
await fetchPage({}, null); await fetchPage({}, null);
assert.equal(originCalls, before+2);
// Session deletion releases its entries and leaves siblings intact.
await fetchPage({}, 'session-B');
await plugin.event({event: {type: 'session.deleted', properties: {info: {id: 'session-A'}}}});
body = 'after deletion';
assert.equal((await fetchPage()).output, 'after deletion');
assert.equal((await fetchPage({}, 'session-B')).output, 'new process');
// TTL is measured from insertion and hits do not extend it.
await plugin.dispose();
const realNow = Date.now;
let now = realNow(); Date.now = () => now;
body = 'before expiry'; await fetchPage();
now += 59999; body = 'after expiry';
assert.equal((await fetchPage()).output, 'before expiry');
now += 1;
assert.equal((await fetchPage()).output, 'after expiry');
Date.now = realNow;
// Bound retention: the oldest of 129 small entries is evicted.
await plugin.dispose();
for (let i=0; i<129; i++) await fetchPage({url: 'https://example.org/' + i});
before = originCalls;
await fetchPage({url: 'https://example.org/128'});
assert.equal(originCalls, before);
await fetchPage({url: 'https://example.org/0'});
assert.equal(originCalls, before+1);
// Large results also respect the 32 MiB serialized-cache budget.
await plugin.dispose();
body = 'x'.repeat(5*1024*1024);
for (let i=0; i<7; i++) await fetchPage({url: 'https://example.org/large/' + i});
before = originCalls;
await fetchPage({url: 'https://example.org/large/6'});
assert.equal(originCalls, before);
await fetchPage({url: 'https://example.org/large/0'});
assert.equal(originCalls, before+1);

await plugin.dispose(); body = 'retry'; status = 429;
before = originCalls;
for (let i=0;i<2;i++) await assert.rejects(fetchPage({url: 'https://example.org/failure'}), /429/);
assert.equal(originCalls, before+2);
status = 200;
assert.equal((await fetchPage({url: 'https://example.org/failure'})).output, 'retry');
for (const policy of [{'Cache-Control': 'private'}, {'Cache-Control': 'no-store'}, {'Cache-Control': 'no-cache'}, {'Set-Cookie': 'session=value'}]) {
  await plugin.dispose(); headers = {...policy, 'Content-Type': 'text/plain'}; before = originCalls;
  await fetchPage(); await fetchPage();
  assert.equal(originCalls, before+2);
}
headers = {'Content-Length': String(6*1024*1024)};
await assert.rejects(fetchPage({url:'https://example.org/large'}), /5MB/);
headers = {}; body = 'x'.repeat(5*1024*1024+1);
await assert.rejects(fetchPage({url:'https://example.org/large-stream'}), /5MB/);
console.log('webfetch checks passed: per-session isolation, redirects, images, expiry, eviction, permissions and filtering');
