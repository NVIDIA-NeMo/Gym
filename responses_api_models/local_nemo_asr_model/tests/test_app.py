# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Offline tests: a fake engine replaces NeMo and the server process is mocked, so no GPU or checkpoint is needed."""

import asyncio
import io
import json
import os
import socket
import sys
import threading
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest
import soundfile as sf
import yaml
from aiohttp import FormData
from aiohttp.test_utils import TestClient, TestServer

from nemo_gym.client import ServerClient
from nemo_gym.server_runtime.ray_support import entrypoint_ray_enabled
from responses_api_models.local_nemo_asr_model import app as app_module
from responses_api_models.local_nemo_asr_model import nemo_asr_server as srv
from responses_api_models.local_nemo_asr_model.app import LocalNeMoASRModel
from responses_api_models.local_nemo_asr_model.server_config import LocalNeMoASRModelConfig


SERVER_DIR = Path(__file__).resolve().parents[1]
PROMPTS = {"en-US": 0, "de-DE": 1, "zh-CN": 4, "auto": 101}
MODEL = "nvidia/nemotron-3.5-asr-streaming-0.6b"


# ---------------------------------------------------------------------------------------------- transcription server
class FakeEngine:
    prompt_dictionary = PROMPTS
    sample_rate = 16000
    frame_seconds = 0.08

    def __init__(self):
        self.calls: list[tuple[str, int]] = []

    def load_audio(self, path):
        audio, rate = sf.read(path, dtype="float32")
        assert rate == 16000
        return audio

    def encoder_frames(self, num_samples):
        return srv.StreamingEngine.encoder_frames(self, num_samples)

    def transcribe(self, audios, locale):
        self.calls.append((locale, len(audios)))
        return [srv.Transcript(text=f"{locale} {len(a)}", num_tokens=3) for a in audios]


def wav_bytes(seconds=1.0):
    buffer = io.BytesIO()
    sf.write(buffer, np.zeros(int(16000 * seconds), dtype="float32"), 16000, format="WAV", subtype="FLOAT")
    return buffer.getvalue()


def form(language="en", model="test-asr", **fields):
    data = FormData()
    data.add_field("file", wav_bytes(), filename="clip.wav", content_type="audio/wav")
    for name, value in {"language": language, "model": model, **fields}.items():
        if value is not None:
            data.add_field(name, str(value))
    return data


async def with_client(engine, body, max_batch_size=8, max_wait_s=0.05):
    app = srv.build_app(engine, "test-asr", max_batch_size, max_wait_s)
    async with TestClient(TestServer(app)) as client:
        return await body(client)


def parse_sse(text):
    chunks, usage = [], None
    for line in text.splitlines():
        if not line.startswith("data:"):
            continue
        data = line[len("data:") :].strip()
        if data == "[DONE]":
            break
        event = json.loads(data)
        for choice in event.get("choices") or []:
            chunks.append((choice.get("delta") or {}).get("content") or "")
        if event.get("usage"):
            usage = event["usage"]
    return "".join(chunks), usage


@pytest.mark.parametrize(
    "language, expected",
    [("en", "en-US"), ("de-DE", "de-DE"), (None, "auto"), ("", "auto"), ("auto", "auto"), ("zh", "zh-CN")],
)
def test_resolve_locale(language, expected):
    assert srv.resolve_locale(language, PROMPTS) == expected


@pytest.mark.parametrize("language", ["xx", "fr", "fr-FR"])
def test_resolve_locale_rejects_unknown(language):
    with pytest.raises(ValueError):
        srv.resolve_locale(language, PROMPTS)


def test_json_response():
    async def body(client):
        response = await client.post("/v1/audio/transcriptions", data=form(response_format="json"))
        return response.status, await response.json()

    status, payload = asyncio.run(with_client(FakeEngine(), body))
    assert status == 200
    assert payload == {"text": "en-US 16000", "usage": {"type": "duration", "seconds": 1}}


def test_stream_with_usage_matches_adapter_parser():
    async def body(client):
        response = await client.post(
            "/v1/audio/transcriptions", data=form(language="de", stream="true", stream_include_usage="true")
        )
        return response.status, response.headers["Content-Type"], await response.text()

    status, content_type, text = asyncio.run(with_client(FakeEngine(), body))
    assert status == 200 and content_type.startswith("text/event-stream")
    assert LocalNeMoASRModel._parse_stream(text) == parse_sse(text)
    transcript, usage = parse_sse(text)
    assert transcript == "de-DE 16000"
    assert usage == {"prompt_tokens": 13, "completion_tokens": 3, "total_tokens": 16}  # 1 s / 80 ms -> 13 frames
    assert text.rstrip().endswith("data: [DONE]")


def test_text_response_format():
    async def body(client):
        response = await client.post("/v1/audio/transcriptions", data=form(response_format="text"))
        return response.status, await response.text()

    assert asyncio.run(with_client(FakeEngine(), body)) == (200, "en-US 16000")


@pytest.mark.parametrize(
    "fields, status", [({"language": "xx"}, 400), ({"model": "other-model"}, 404), ({"response_format": "srt"}, 400)]
)
def test_request_errors(fields, status):
    async def body(client):
        response = await client.post("/v1/audio/transcriptions", data=form(**fields))
        return response.status, await response.json()

    got, payload = asyncio.run(with_client(FakeEngine(), body))
    assert got == status and payload["error"]["code"] == status


def test_missing_file_and_bad_audio():
    async def body(client):
        missing = FormData()
        missing.add_field("language", "en")
        r1 = await client.post("/v1/audio/transcriptions", data=missing)
        bad = FormData()
        bad.add_field("file", b"not audio", filename="clip.wav", content_type="audio/wav")
        r2 = await client.post("/v1/audio/transcriptions", data=bad)
        return r1.status, r2.status

    assert asyncio.run(with_client(FakeEngine(), body)) == (400, 400)


def test_batches_hold_one_language():
    engine = FakeEngine()

    async def body(client):
        languages = ["en", "de", "en", "de", "en"]
        responses = await asyncio.gather(
            *(client.post("/v1/audio/transcriptions", data=form(language=lang)) for lang in languages)
        )
        return [(await r.json())["text"] for r in responses]

    texts = asyncio.run(with_client(engine, body, max_batch_size=8, max_wait_s=0.2))
    assert texts == ["en-US 16000", "de-DE 16000", "en-US 16000", "de-DE 16000", "en-US 16000"]
    assert sorted(engine.calls) == [("de-DE", 2), ("en-US", 3)]


def test_full_queue_runs_without_waiting():
    engine = FakeEngine()

    async def body(client):
        return await asyncio.gather(*(client.post("/v1/audio/transcriptions", data=form()) for _ in range(4)))

    asyncio.run(with_client(engine, body, max_batch_size=2, max_wait_s=30.0))  # would time out if it waited 30 s
    assert engine.calls == [("en-US", 2), ("en-US", 2)]


def test_health_models_and_stats():
    async def body(client):
        health = await client.get("/health")
        models = await (await client.get("/v1/models")).json()
        stats = await (await client.get("/stats")).json()
        return health.status, models, stats

    status, models, stats = asyncio.run(with_client(FakeEngine(), body))
    assert status == 200
    assert models["data"][0]["id"] == "test-asr"
    assert stats == {"batches": 0, "clips": 0, "queued": {}}


def test_run_server_serves_from_a_thread(monkeypatch):
    """`run_server` installs no signal handlers, so it also runs in a thread."""
    engine = FakeEngine()
    monkeypatch.setattr(srv, "load_engine", lambda model, **kwargs: engine)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    thread = threading.Thread(
        target=srv.run_server, kwargs=dict(model="m", host="127.0.0.1", port=port, max_wait_ms=1), daemon=True
    )
    thread.start()

    async def call():
        import aiohttp

        for _ in range(100):
            try:
                async with aiohttp.ClientSession() as session:
                    async with session.post(
                        f"http://127.0.0.1:{port}/v1/audio/transcriptions", data=form(model="m")
                    ) as response:
                        return response.status, await response.json()
            except aiohttp.ClientConnectionError:
                await asyncio.sleep(0.05)
        raise AssertionError("server did not start")

    assert asyncio.run(call()) == (200, {"text": "en-US 16000", "usage": {"type": "duration", "seconds": 1}})
    assert thread.is_alive()


# ------------------------------------------------------------------------------------------------ checkpoint lookup
@pytest.mark.parametrize(
    "model",
    [
        MODEL,
        f"https://huggingface.co/{MODEL}",
        f"https://huggingface.co/{MODEL}/",
        f"https://huggingface.co/{MODEL}/tree/main",
        f"hf://{MODEL}",
    ],
)
def test_hf_repo_id(model):
    assert srv.hf_repo_id(model) == MODEL


def test_hf_repo_id_rejects_a_bare_name():
    with pytest.raises(ValueError):
        srv.hf_repo_id("model.nemo")


def test_local_file_and_folder(tmp_path):
    nemo = tmp_path / "sub" / "model.nemo"
    nemo.parent.mkdir()
    nemo.write_bytes(b"")
    assert srv.resolve_nemo_checkpoint(str(nemo)) == str(nemo)
    assert srv.resolve_nemo_checkpoint(str(tmp_path)) == str(nemo)
    (tmp_path / "other.nemo").write_bytes(b"")
    with pytest.raises(ValueError, match="exactly one .nemo"):
        srv.resolve_nemo_checkpoint(str(tmp_path))


def test_hugging_face_download(monkeypatch, tmp_path):
    import huggingface_hub

    (tmp_path / "nemotron-3.5-asr-streaming-0.6b.nemo").write_bytes(b"")
    calls = []

    def fake_snapshot_download(**kwargs):
        calls.append(kwargs)
        return str(tmp_path)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake_snapshot_download)
    path = srv.resolve_nemo_checkpoint(f"https://huggingface.co/{MODEL}", revision="abc123", cache_dir="/hf/hub")
    assert path == str(tmp_path / "nemotron-3.5-asr-streaming-0.6b.nemo")
    assert calls == [dict(repo_id=MODEL, revision="abc123", allow_patterns=["*.nemo"], cache_dir="/hf/hub")]


# ------------------------------------------------------------------------------------------------ Gym model server
def _config(**overrides) -> LocalNeMoASRModelConfig:
    return LocalNeMoASRModelConfig(
        **{"host": "", "port": 0, "entrypoint": "", "name": "policy_model", "model": MODEL, **overrides}
    )


def _model(**overrides) -> LocalNeMoASRModel:
    return LocalNeMoASRModel(
        config=_config(**overrides), server_client=MagicMock(spec=ServerClient, global_config_dict={})
    )


def test_entrypoint_does_not_use_ray():
    """Gym starts Ray only for servers that declare it; this one needs only a plain Gym install."""
    assert entrypoint_ray_enabled(SERVER_DIR / "app.py") is False


def test_shipped_config_matches_the_validated_settings():
    shipped = yaml.safe_load((SERVER_DIR / "configs/local_nemo_asr_model.yaml").read_text())
    block = shipped["policy_model"]["responses_api_models"]["local_nemo_asr_model"]
    assert block.pop("model") == "${policy_model_name}"
    config = LocalNeMoASRModelConfig(host="", port=0, name="policy_model", model=MODEL, **block)
    assert config.base_url is None
    assert config.att_context_size == [56, 3]
    assert (config.max_batch_size, config.amp_dtype, config.strip_lang_tags) == (128, "float16", True)
    assert config.amp is True
    assert config.num_concurrent_requests > config.max_batch_size


def test_external_base_url_skips_the_launch(monkeypatch):
    popen = MagicMock()
    monkeypatch.setattr(app_module.subprocess, "Popen", popen)
    model = _model(base_url="http://asr:8000/v1")
    model.start_nemo_asr_server()
    popen.assert_not_called()
    assert model.config.base_url == "http://asr:8000/v1"


@pytest.fixture
def launch(monkeypatch):
    """Mock the child process and the readiness probe; return the mocked Popen."""
    popen = MagicMock()
    popen.return_value.poll.return_value = None  # running
    monkeypatch.setattr(app_module.subprocess, "Popen", popen)
    monkeypatch.setattr(app_module.atexit, "register", lambda function: None)
    monkeypatch.setattr(app_module, "find_open_port", lambda disallowed_ports: 12345)
    monkeypatch.setattr(app_module, "get_global_config_dict", lambda: {app_module.DISALLOWED_PORTS_KEY_NAME: []})
    monkeypatch.setattr(app_module, "get_hf_token", lambda: "secret-token")
    monkeypatch.setattr(app_module, "sleep", lambda seconds: None)
    monkeypatch.setenv("PYTHONPATH", "/somewhere/else")
    return popen


def test_launch_starts_the_server_process_and_waits(launch, monkeypatch):
    probes = []

    def fake_get(url, timeout):
        probes.append(url)
        if len(probes) < 3:
            raise app_module.ConnectionError("not up yet")

    monkeypatch.setattr(app_module.requests, "get", fake_get)
    model = _model()
    model.start_nemo_asr_server()

    assert model.config.base_url == "http://127.0.0.1:12345/v1"
    assert probes == ["http://127.0.0.1:12345/v1/models"] * 3
    command = launch.call_args.args[0]
    env = launch.call_args.kwargs["env"]
    assert command[:2] == [sys.executable, str(SERVER_DIR / "nemo_asr_server.py")]
    assert "PYTHONPATH" not in env  # the caller's PYTHONPATH does not reach NeMo
    assert env["HF_TOKEN"] == "secret-token"
    assert "start_new_session" not in launch.call_args.kwargs  # stays in this server's process group

    # The command line is the one nemo_asr_server.py parses.
    args = srv.parse_args(command[2:])
    assert args.model == args.served_model_name == MODEL
    assert (args.host, args.port, args.att_context_size, args.max_batch_size) == ("127.0.0.1", 12345, [56, 3], 128)
    assert (args.no_amp, args.amp_dtype, args.keep_lang_tags, args.device) == (False, "float16", False, "cuda:0")
    assert args.parent_pid == os.getpid() and args.revision is None


def test_local_checkpoint_path_and_options(launch, monkeypatch, tmp_path):
    monkeypatch.setattr(app_module.requests, "get", lambda url, timeout: None)
    (tmp_path / "model.nemo").write_bytes(b"")
    monkeypatch.chdir(tmp_path)
    model = _model(
        model="model.nemo",
        hf_home="/data/hf",
        model_revision="abc",
        amp=False,
        strip_lang_tags=False,
        att_context_size=None,
    )
    model.start_nemo_asr_server()
    args = srv.parse_args(launch.call_args.args[0][2:])
    assert args.model == str(tmp_path / "model.nemo")
    assert args.served_model_name == "model.nemo"
    assert (args.revision, args.no_amp, args.keep_lang_tags, args.att_context_size) == ("abc", True, True, None)
    assert launch.call_args.kwargs["env"]["HF_HOME"] == "/data/hf"


def test_server_exit_fails_startup(launch, monkeypatch):
    launch.return_value.poll.return_value = 1
    monkeypatch.setattr(app_module.requests, "get", MagicMock(side_effect=app_module.ConnectionError()))
    with pytest.raises(RuntimeError, match="exited with code 1"):
        _model().start_nemo_asr_server()


def test_startup_timeout_stops_the_server(launch, monkeypatch):
    def never_ready(url, timeout_s, read_timeout_s, read_body):
        raise app_module.ConnectionError()

    monkeypatch.setattr(app_module, "get_within_deadline", never_ready)
    clock = iter(range(0, 10_000, 5))
    monkeypatch.setattr(app_module, "monotonic", lambda: next(clock))
    with pytest.raises(TimeoutError, match="not ready within 20"):
        _model(server_ready_timeout_seconds=20).start_nemo_asr_server()
    launch.return_value.terminate.assert_called_once()


def test_server_stops_when_its_parent_is_gone(monkeypatch):
    """A server whose Gym model server died exits instead of holding the GPU."""
    monkeypatch.setattr(srv, "load_engine", lambda model, **kwargs: FakeEngine())
    monkeypatch.setattr(srv, "PARENT_CHECK_SECONDS", 0.01)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    thread = threading.Thread(
        target=srv.run_server, kwargs=dict(model="m", host="127.0.0.1", port=port, parent_pid=-1), daemon=True
    )
    thread.start()
    thread.join(timeout=10)
    assert not thread.is_alive()


def test_interrupt_exits_quietly(monkeypatch, caplog):
    """Gym stops its servers with SIGINT; the server logs one line instead of a traceback."""

    def interrupted(args):
        raise KeyboardInterrupt

    monkeypatch.setattr(srv, "_run_from_args", interrupted)
    with caplog.at_level("INFO", logger="nemo_asr_server"):
        srv.main(["--model", MODEL])
    assert "Interrupted; server stopped." in caplog.text
