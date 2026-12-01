# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The bundled provider plugin, loaded the way OpenClaw loads it."""

import json
import os
import shlex
import shutil
import subprocess
from pathlib import Path

import pytest

from nemo_gym.sandbox import AsyncSandbox, DockerProvider, SandboxSpec
from responses_api_agents.openclaw_agent.app import _sandbox_prepare_command
from responses_api_agents.openclaw_agent.sandbox import PROVIDER_REPLAY_READY, PROVIDER_REPLAY_RECEIPT


PLUGIN = Path(__file__).parents[1] / "provider_plugin"


@pytest.mark.skipif(shutil.which("node") is None, reason="node is required to load the provider plugin")
def test_provider_plugin_writes_the_receipt_the_adapter_checks(tmp_path):
    shutil.copytree(PLUGIN, tmp_path / "provider_plugin")
    script = """
const plugin = (await import(process.argv[1])).default;
const providers = [];
plugin.register({ registerProvider: (provider) => providers.push(provider) });
const [provider] = providers;
const policy = provider.buildReplayPolicy({ provider: provider.id, modelApi: "openai-completions" });
console.log(JSON.stringify({ id: plugin.id, providers: providers.map((p) => p.id), policy }));
"""
    result = subprocess.run(
        ["node", "--input-type=module", "-e", script, (tmp_path / "provider_plugin/index.mjs").as_uri()],
        env={**os.environ, "NEMO_GYM_OPENCLAW_REPLAY_RECEIPT": str(tmp_path / PROVIDER_REPLAY_RECEIPT)},
        capture_output=True,
        text=True,
        errors="replace",
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    loaded = json.loads(result.stdout)
    manifest = json.loads((PLUGIN / "openclaw.plugin.json").read_text())
    assert loaded["id"] == manifest["id"] == "nemo-gym"
    assert loaded["providers"] == manifest["providers"] == ["nemo"]
    # OpenClaw's openai-completions policy without tool-call ID sanitization or reasoning removal.
    assert loaded["policy"] == {
        "sanitizeToolCallIds": False,
        "dropReasoningFromHistory": False,
        "applyAssistantFirstOrderingFix": True,
        "validateGeminiTurns": True,
        "validateAnthropicTurns": True,
    }
    assert (tmp_path / PROVIDER_REPLAY_RECEIPT).read_text() == PROVIDER_REPLAY_READY


@pytest.mark.skipif(shutil.which("node") is None, reason="node is required to load the provider plugin")
def test_replay_preservation_requires_the_same_session_and_unchanged_calls():
    script = """
import assert from "node:assert/strict";
const plugin = (await import(process.argv[1])).default;
let provider;
plugin.register({ registerProvider: (value) => { provider = value; } });
const original = {
  role: "assistant", stopReason: "toolUse", content: [
    { type: "text", text: "\\n\\n" },
    { type: "toolCall", id: "call.original:1", name: "bash", arguments: { command: "printf evidence", timeout: 5 } },
  ],
};
let sent;
const streamFn = async (model, context, options) => {
  sent = await options.onPayload(context.payload, model);
  return {
    async *[Symbol.asyncIterator]() {
      yield { type: "toolcall_start", contentIndex: 1, partial: original };
      yield { type: "done", reason: "toolUse", message: original };
    },
    result: async () => original,
  };
};
const replay = () => ({ messages: [{ role: "assistant", content: null, tool_calls: [{
  id: "call.original:1", type: "function",
  function: { name: "exec", arguments: '{"command":"printf evidence","timeout":5}' },
}] }] });
const model = { api: "openai-completions", provider: "nemo", id: "test", baseUrl: "http://model.invalid" };
const wrapped = provider.wrapStreamFn({ streamFn });
const first = await wrapped(model, { payload: { messages: [] } }, { sessionId: "one" });
for await (const event of first) {
  // The actual runner mutates both partial and terminal assistant messages.
  (event.partial ?? event.message).content[1].name = "exec";
}
assert.equal(original.content[1].name, "bash");
assert.equal((await first.result()).content[1].name, "bash");
await wrapped(model, { payload: replay() }, {
  sessionId: "one", onPayload: async (payload) => ({ ...payload, retained: true }),
});
assert.equal(sent.retained, true);
assert.equal(sent.messages[0].content, "\\n\\n");
assert.equal(sent.messages[0].tool_calls[0].function.name, "bash");
for (const change of [
  (payload) => { payload.messages[0].tool_calls[0].function.arguments = '{"command":"different"}'; },
  (payload) => { payload.messages[0].tool_calls[0].function.arguments = '{"timeout":5,"command":"printf evidence"}'; },
  (payload) => { payload.messages[0].tool_calls[0].id = "unobserved"; },
  (payload) => { payload.messages[0].tool_calls[0].function.name = "other"; },
  (payload) => { payload.messages[0].content = "edited"; },
  (payload) => { payload.messages[0].tool_calls.push(structuredClone(payload.messages[0].tool_calls[0])); },
]) {
  const payload = replay();
  change(payload);
  const expected = structuredClone(payload);
  await wrapped(model, { payload }, { sessionId: "one" });
  assert.deepEqual(sent, expected);
}
await wrapped(model, { payload: replay() }, { sessionId: "another" });
assert.deepEqual(sent, replay());
await wrapped({ ...model, id: "another" }, { payload: replay() }, { sessionId: "one" });
assert.deepEqual(sent, replay());
// Reusing a call ID in a second completed model response makes restoration ambiguous.
const repeated = await wrapped(model, { payload: { messages: [] } }, { sessionId: "one" });
await repeated.result();
await wrapped(model, { payload: replay() }, { sessionId: "one" });
assert.deepEqual(sent, replay());
"""
    result = subprocess.run(
        ["node", "--input-type=module", "-e", script, (PLUGIN / "index.mjs").as_uri()],
        capture_output=True,
        text=True,
        errors="replace",
        timeout=30,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.integration
@pytest.mark.skipif(shutil.which("docker") is None, reason="Docker is required for the non-root upload regression")
async def test_non_root_docker_upload_keeps_the_provider_receipt_writable() -> None:
    """Set GYM_TEST_OPENCLAW_DOCKER_IMAGE to a local image with Bash and Node 22.19.0 or newer."""
    image = os.environ.get("GYM_TEST_OPENCLAW_DOCKER_IMAGE")
    if not image:
        pytest.skip("set GYM_TEST_OPENCLAW_DOCKER_IMAGE to run the real Docker provider regression")
    sandbox = AsyncSandbox(DockerProvider(create={"network": "none"}, exec={"exec_shell": "sh"}))
    directory = "/tmp/nemo-gym-openclaw-sessions/session"
    try:
        await sandbox.start(
            SandboxSpec(
                image=image,
                user="65534:65534",
                workdir="/tmp",
                ttl_s=120,
                provider_options={"run_args": ["--pull", "never"]},
            )
        )
        prepared = await sandbox.exec(
            "mkdir -p /tmp/task && " + _sandbox_prepare_command("/tmp/task", directory, "/tmp/openclaw-runtime"),
            timeout_s=30,
        )
        assert prepared.return_code == 0 and not prepared.error_type, prepared.stderr or prepared.stdout
        # Exercise DockerProvider.upload_file: it creates missing parents and uploads files as root.
        for name in ("index.mjs", "openclaw.plugin.json"):
            await sandbox.upload(PLUGIN / name, f"{directory}/provider_plugin/{name}")
        script = """
import { readFileSync, statSync } from "node:fs";
const pluginUrl = new URL(process.argv[1]);
const plugin = (await import(pluginUrl.href)).default;
let provider;
plugin.register({ registerProvider: (value) => { provider = value; } });
provider.buildReplayPolicy({ provider: "nemo", modelApi: "openai-completions" });
console.log(JSON.stringify({
  uid: process.getuid(),
  directoryOwner: statSync(new URL(".", pluginUrl)).uid,
  receiptOwner: statSync(new URL("policy.ready", pluginUrl)).uid,
  receipt: readFileSync(new URL("policy.ready", pluginUrl), "utf8"),
}));
"""
        loaded = await sandbox.exec(
            shlex.join(["node", "--input-type=module", "-e", script, f"file://{directory}/provider_plugin/index.mjs"]),
            env={"NEMO_GYM_OPENCLAW_REPLAY_RECEIPT": f"{directory}/{PROVIDER_REPLAY_RECEIPT}"},
            timeout_s=30,
        )
        assert loaded.return_code == 0 and not loaded.error_type, loaded.stderr or loaded.stdout
        assert json.loads(loaded.stdout) == {
            "uid": 65534,
            "directoryOwner": 65534,
            "receiptOwner": 65534,
            "receipt": PROVIDER_REPLAY_READY,
        }
    finally:
        await sandbox.stop()
