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
"""OpenAI-compatible transcription server for NeMo cache-aware streaming ASR checkpoints (.nemo).

Serves ``POST /v1/audio/transcriptions``, the endpoint the ``audio_transcription_model`` adapter calls, straight from
a ``.nemo`` file: no conversion, NeMo itself runs the model. Inference repeats the calls of NeMo's
``examples/asr/asr_cache_aware_streaming/speech_to_text_cache_aware_streaming_infer.py``
(``set_default_att_context_size``, ``change_decoding_strategy``, ``set_inference_language_prompt``,
``CacheAwareStreamingAudioBuffer``, ``conformer_stream_step``), so every clip is streamed chunk by chunk with encoder
caches, as a live stream would be. Only the HTTP request carries the whole clip.

Built for prompt-conditioned cache-aware RNNT models (``EncDecRNNTBPEModelWithPrompt``) such as Nemotron 3.5 ASR
Streaming (``nvidia/nemotron-3.5-asr-streaming-0.6b``); models without a language prompt also work and ignore
``language``.

Batching: the language prompt is a model-wide setting, so requests queue per language and a batch holds one language.
One GPU worker runs the batches in turn. As in the reference script, batch composition (padding) can change a few
outputs slightly under fp16 autocast.

``app.py`` starts this script as a child process on the GPU. It also runs on its own, for example::

    python nemo_asr_server.py --model nvidia/nemotron-3.5-asr-streaming-0.6b --port 8000 --att-context-size 56 3
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import math
import os
import shutil
import tempfile
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

from aiohttp import web


LOG = logging.getLogger("nemo_asr_server")

# ISO-639-1 code -> prompt locale. Same table as the reference decode script (get_target_lang). A request may also
# name a prompt-dictionary key (e.g. "de-DE") or "auto" directly.
LANG2LOCALE = {
    "ar": "ar-AR", "bg": "bg-BG", "cs": "cs-CZ", "da": "da-DK", "de": "de-DE", "el": "el-GR", "en": "en-US",
    "es": "es-US", "et": "et-EE", "fi": "fi-FI", "fr": "fr-FR", "he": "he-IL", "hi": "hi-IN", "hr": "hr-HR",
    "hu": "hu-HU", "it": "it-IT", "ja": "ja-JP", "ko": "ko-KR", "lt": "lt-LT", "lv": "lv-LV", "mt": "mt-MT",
    "nb": "nb-NO", "nl": "nl-NL", "pl": "pl-PL", "pt": "pt-PT", "ro": "ro-RO", "ru": "ru-RU", "sk": "sk-SK",
    "sl": "sl-SI", "sv": "sv-SE", "th": "th-TH", "tr": "tr-TR", "uk": "uk-UA", "vi": "vi-VN", "zh": "zh-CN",
}  # fmt: skip

_HF_URL_PREFIXES = ("https://huggingface.co/", "http://huggingface.co/", "hf://")
_YAML_NODES_ENV = "OMEGACONF_MAX_YAML_EXPANDED_NODES"
_MAX_CHECKPOINT_YAML_NODES = 1_000_000
PARENT_CHECK_SECONDS = 2.0


def resolve_locale(language: Optional[str], prompt_dictionary: dict) -> str:
    """Request ``language`` (ISO 639-1 code, prompt locale or 'auto'; empty means 'auto') -> prompt-dictionary key."""
    lang = (language or "auto").strip()
    locale = LANG2LOCALE.get(lang)
    if locale in prompt_dictionary:
        return locale
    if lang in prompt_dictionary:
        return lang
    raise ValueError(
        f"Unsupported language {language!r}: neither an ISO 639-1 code mapped to one of the model's prompt "
        "locales nor a prompt-dictionary key"
    )


def hf_repo_id(model: str) -> str:
    """``org/name`` from a Hugging Face model id or model page URL (``https://huggingface.co/org/name[/...]``)."""
    repo = model.strip()
    for prefix in _HF_URL_PREFIXES:
        if repo.startswith(prefix):
            repo = repo[len(prefix) :]
            break
    parts = [part for part in repo.split("/") if part]
    if len(parts) < 2:
        raise ValueError(f"{model!r} is neither a local .nemo file or folder nor a Hugging Face model id or URL")
    return "/".join(parts[:2])


def _single_nemo_file(folder: Path, source: str) -> str:
    found = sorted(folder.rglob("*.nemo"))
    if len(found) != 1:
        raise ValueError(f"Expected exactly one .nemo file in {source}, found {[str(path) for path in found]}")
    return str(found[0])


def resolve_nemo_checkpoint(model: str, revision: Optional[str] = None, cache_dir: Optional[str] = None) -> str:
    """Local path of the ``.nemo`` checkpoint named by ``model``.

    ``model`` is a local ``.nemo`` file, a local folder holding one ``.nemo`` file, or a Hugging Face model id or URL
    whose repository holds one ``.nemo`` file. A Hugging Face model is downloaded once into the Hugging Face cache
    (``cache_dir``, by default ``$HF_HOME/hub``) and reused from there.
    """
    local = Path(model).expanduser()
    if local.is_file():
        return str(local)
    if local.is_dir():
        return _single_nemo_file(local, str(local))

    from huggingface_hub import snapshot_download

    repo_id = hf_repo_id(model)
    LOG.info("Downloading the .nemo checkpoint of %s (revision %s) from Hugging Face", repo_id, revision or "main")
    snapshot = snapshot_download(repo_id=repo_id, revision=revision, allow_patterns=["*.nemo"], cache_dir=cache_dir)
    return _single_nemo_file(Path(snapshot), f"Hugging Face repository {repo_id}")


@dataclass
class Transcript:
    text: str
    num_tokens: int  # emitted RNNT tokens (completion_tokens)


class StreamingEngine:
    """Loads the .nemo once and transcribes one same-language batch with NeMo's cache-aware streaming loop."""

    def __init__(
        self,
        nemo_path: str,
        att_context_size: Optional[list[int]],
        amp: bool,
        amp_dtype: str,
        device: str,
        strip_lang_tags: bool,
        matmul_precision: str,
    ):
        import torch
        from nemo.collections.asr.models import ASRModel
        from nemo.collections.asr.parts.submodules.rnnt_decoding import RNNTDecodingConfig
        from nemo.collections.asr.parts.utils.streaming_utils import CacheAwareStreamingAudioBuffer
        from nemo.utils import model_utils

        self.torch = torch
        torch.set_grad_enabled(False)
        torch.set_float32_matmul_precision(matmul_precision)
        self.device = torch.device(device)

        # omegaconf>=2.4.1 stops reading YAML past 10,000 expanded nodes. The config of Nemotron 3.5 ASR Streaming
        # has no aliases but 27,565 nodes (its language prompt tables), so allow more, still bounded.
        os.environ.setdefault(_YAML_NODES_ENV, str(_MAX_CHECKPOINT_YAML_NODES))

        # setup_model(): restore with the class named in the checkpoint's config.
        model_cfg = ASRModel.restore_from(restore_path=nemo_path, return_config=True)
        model_class = model_utils.import_class_by_path(model_cfg.target)
        LOG.info("Restoring %s from %s", model_class.__name__, nemo_path)
        model = model_class.restore_from(restore_path=nemo_path, map_location=self.device)
        if not hasattr(model, "conformer_stream_step") or not hasattr(model.encoder, "get_initial_cache_state"):
            raise ValueError(f"{model_class.__name__} is not a cache-aware streaming model")

        if att_context_size is not None:
            if not hasattr(model.encoder, "set_default_att_context_size"):
                raise ValueError("Model does not support multiple lookaheads (att_context_size).")
            model.encoder.set_default_att_context_size(att_context_size=list(att_context_size))

        # The reference decode passes decoder_type=rnnt: greedy RNNT decoding with fused_batch_size=-1.
        if hasattr(model, "joint"):
            decoding_cfg = RNNTDecodingConfig(fused_batch_size=-1)
            if hasattr(model, "cur_decoder"):
                model.change_decoding_strategy(decoding_cfg, decoder_type="rnnt")
            else:
                model.change_decoding_strategy(decoding_cfg)

        # NeMo main (since #16838) names the prompt setter set_inference_language_prompt, as its reference script
        # calls it; older checkouts only have set_inference_prompt.
        self._set_prompt = getattr(model, "set_inference_language_prompt", None) or getattr(
            model, "set_inference_prompt", None
        )
        self.prompt_dictionary: dict = {}
        if self._set_prompt is not None:
            self.prompt_dictionary = dict(model.cfg.model_defaults.get("prompt_dictionary", {}))
            self._set_prompt("auto")
            model.decoding.set_strip_lang_tags(strip_lang_tags, lang_tag_pattern=None)

        self.model = model.to(device=self.device, dtype=torch.float32)  # cache-aware models need float32 weights
        self.model.eval()
        self.buffer = CacheAwareStreamingAudioBuffer(
            model=self.model, online_normalization=False, pad_and_drop_preencoded=False
        )
        self.amp = amp
        self.amp_dtype = torch.float16 if amp_dtype == "float16" else torch.bfloat16
        self.sample_rate = int(self.model.cfg.preprocessor.sample_rate)
        subsampling = getattr(self.model.encoder, "subsampling_factor", None) or self.model.cfg.encoder.get(
            "subsampling_factor", 1
        )
        self.frame_seconds = float(self.model.cfg.preprocessor.window_stride) * int(subsampling)
        streaming_cfg = self.model.encoder.streaming_cfg
        LOG.info(
            "Ready: att_context_size=%s, chunk=%s, amp=%s (%s), %d prompt languages, encoder frame %.3f s",
            getattr(self.model.encoder, "att_context_size", None),
            getattr(streaming_cfg, "chunk_size", None),
            amp,
            amp_dtype,
            len(self.prompt_dictionary),
            self.frame_seconds,
        )

    def load_audio(self, path: str):
        """Read and resample to 16 kHz mono exactly as ``CacheAwareStreamingAudioBuffer.append_audio_file`` does."""
        from nemo.collections.asr.parts.preprocessing.segment import get_samples

        return get_samples(path)

    def encoder_frames(self, num_samples: int) -> int:
        return max(1, math.ceil(num_samples / self.sample_rate / self.frame_seconds))

    def transcribe(self, audios: list, locale: Optional[str]) -> list[Transcript]:
        """Stream a batch of same-language clips (float32 sample arrays at 16 kHz) through the model."""
        torch = self.torch
        if self.prompt_dictionary:
            self._set_prompt(locale or "auto")
        self.buffer.reset_buffer()
        try:
            for audio in audios:
                self.buffer.append_audio(audio, stream_id=-1)
            with torch.amp.autocast(self.device.type, dtype=self.amp_dtype, enabled=self.amp):
                hypotheses = self._stream()
        finally:
            self.buffer.reset_buffer()
        out = []
        for hyp in hypotheses:
            if hasattr(hyp, "text"):
                y = getattr(hyp, "y_sequence", None)
                out.append(Transcript(text=hyp.text or "", num_tokens=0 if y is None else len(y)))
            else:  # CTC models return plain strings
                out.append(Transcript(text=str(hyp), num_tokens=0))
        return out

    def _stream(self) -> list[Any]:
        """perform_streaming() of the reference script (compare_vs_offline=False, pad_and_drop_preencoded=False)."""
        torch, model, buffer = self.torch, self.model, self.buffer
        batch_size = len(buffer.streams_length)
        cache_last_channel, cache_last_time, cache_last_channel_len = model.encoder.get_initial_cache_state(
            batch_size=batch_size
        )
        previous_hypotheses = None
        pred_out_stream = None
        transcribed = None
        for step_num, (chunk_audio, chunk_lengths) in enumerate(iter(buffer)):
            with torch.inference_mode():
                chunk_audio = chunk_audio.to(torch.float32)
                (
                    pred_out_stream,
                    transcribed,
                    cache_last_channel,
                    cache_last_time,
                    cache_last_channel_len,
                    previous_hypotheses,
                ) = model.conformer_stream_step(
                    processed_signal=chunk_audio,
                    processed_signal_length=chunk_lengths,
                    cache_last_channel=cache_last_channel,
                    cache_last_time=cache_last_time,
                    cache_last_channel_len=cache_last_channel_len,
                    # keep_all_outputs is needed on the last step for models trained with att_context_style=regular
                    keep_all_outputs=buffer.is_buffer_empty(),
                    previous_hypotheses=previous_hypotheses,
                    previous_pred_out=pred_out_stream,
                    # no tokens to drop after downsampling on the first step (no cache yet)
                    drop_extra_pre_encoded=0 if step_num == 0 else model.encoder.streaming_cfg.drop_extra_pre_encoded,
                    return_transcription=True,
                )
        return list(transcribed or [])


@dataclass
class _Pending:
    audio: Any
    future: asyncio.Future
    enqueued: float


class Batcher:
    """Per-language queues. A batch runs when a queue is full or its oldest request has waited max_wait_s."""

    def __init__(self, engine: StreamingEngine, max_batch_size: int, max_wait_s: float):
        self.engine = engine
        self.max_batch_size = max_batch_size
        self.max_wait_s = max_wait_s
        self.queues: dict[Optional[str], list[_Pending]] = {}
        self.wakeup = asyncio.Event()
        self.gpu = ThreadPoolExecutor(max_workers=1, thread_name_prefix="nemo-asr-gpu")
        self.task: Optional[asyncio.Task] = None
        self.batches = 0
        self.clips = 0

    def start(self) -> None:
        self.task = asyncio.create_task(self._run())

    async def stop(self) -> None:
        if self.task:
            self.task.cancel()
        self.gpu.shutdown(wait=False, cancel_futures=True)

    async def submit(self, audio: Any, locale: Optional[str]) -> Transcript:
        future = asyncio.get_running_loop().create_future()
        self.queues.setdefault(locale, []).append(_Pending(audio, future, time.monotonic()))
        self.wakeup.set()
        return await future

    def _pick(self) -> tuple[Optional[str], bool, Optional[float]]:
        """(locale, ready, seconds to wait). Full queues go first, then the queue with the oldest request."""
        now = time.monotonic()
        oldest: Optional[tuple[Optional[str], float]] = None
        for locale, items in self.queues.items():
            if not items:
                continue
            if len(items) >= self.max_batch_size:
                return locale, True, None
            age = now - items[0].enqueued
            if oldest is None or age > oldest[1]:
                oldest = (locale, age)
        if oldest is None:
            return None, False, None
        if oldest[1] >= self.max_wait_s:
            return oldest[0], True, None
        return None, False, self.max_wait_s - oldest[1]

    async def _run(self) -> None:
        loop = asyncio.get_running_loop()
        while True:
            self.wakeup.clear()
            locale, ready, wait = self._pick()
            if not ready:
                try:
                    await asyncio.wait_for(self.wakeup.wait(), timeout=wait)
                except asyncio.TimeoutError:
                    pass
                continue
            queue = self.queues[locale]
            items = [item for item in queue[: self.max_batch_size] if not item.future.done()]
            del queue[: self.max_batch_size]
            if not items:
                continue
            try:
                results = await loop.run_in_executor(
                    self.gpu, self.engine.transcribe, [item.audio for item in items], locale
                )
            except Exception as error:  # one failing batch must not stop the worker
                LOG.exception("Batch of %d (%s) failed", len(items), locale)
                for item in items:
                    if not item.future.done():
                        item.future.set_exception(error)
                continue
            self.batches += 1
            self.clips += len(items)
            for item, result in zip(items, results, strict=True):
                if not item.future.done():
                    item.future.set_result(result)


ENGINE_KEY = web.AppKey("engine", object)  # StreamingEngine (tests pass a stand-in)
MODEL_NAME_KEY = web.AppKey("served_model_name", str)
TMP_DIR_KEY = web.AppKey("tmp_dir", str)
BATCHER_KEY = web.AppKey("batcher", Batcher)


def _error(status: int, message: str) -> web.Response:
    kind = {400: "BadRequestError", 404: "NotFoundError"}.get(status, "InternalServerError")
    return web.json_response({"error": {"message": message, "type": kind, "code": status}}, status=status)


def _truthy(value: Any) -> bool:
    return str(value).strip().lower() in ("1", "true", "yes", "on")


def _sse(payload: dict) -> bytes:
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n".encode()


async def transcriptions(request: web.Request) -> web.StreamResponse:
    app = request.app
    engine: StreamingEngine = app[ENGINE_KEY]
    try:
        form = await request.post()
    except Exception as error:
        return _error(400, f"Invalid multipart/form-data body: {error}")
    upload = form.get("file")
    if upload is None or not hasattr(upload, "file"):
        return _error(400, "Missing 'file' field")
    requested = form.get("model")
    if requested and requested != app[MODEL_NAME_KEY]:
        return _error(404, f"The model `{requested}` does not exist.")
    response_format = form.get("response_format") or "json"
    if response_format not in ("json", "text"):
        return _error(400, f"Unsupported response_format {response_format!r}; use 'json' or 'text'")
    try:
        locale = resolve_locale(form.get("language"), engine.prompt_dictionary) if engine.prompt_dictionary else None
    except ValueError as error:
        return _error(400, str(error))

    # Decode on a CPU thread, through NeMo's own loader (same as the reference's append_audio_file).
    suffix = os.path.splitext(upload.filename or "")[1] or ".wav"
    fd, path = tempfile.mkstemp(prefix="nemo_asr_", suffix=suffix, dir=app[TMP_DIR_KEY])
    try:
        with os.fdopen(fd, "wb") as handle:
            shutil.copyfileobj(upload.file, handle)
        audio = await asyncio.get_running_loop().run_in_executor(None, engine.load_audio, path)
    except Exception as error:
        return _error(400, f"Could not read the audio file: {error}")
    finally:
        os.unlink(path)

    try:
        result = await app[BATCHER_KEY].submit(audio, locale)
    except Exception as error:
        return _error(500, f"Transcription failed: {error}")

    served = app[MODEL_NAME_KEY]
    if _truthy(form.get("stream")):
        # OpenAI/vLLM transcription stream: one delta with the full text, then optional usage, then [DONE].
        response = web.StreamResponse(headers={"Content-Type": "text/event-stream", "Cache-Control": "no-cache"})
        await response.prepare(request)
        base = {"id": f"trsc-{uuid.uuid4().hex}", "object": "transcription.chunk", "created": int(time.time())}
        base["model"] = served
        delta = {"delta": {"content": result.text}, "finish_reason": "stop", "stop_reason": None}
        await response.write(_sse({**base, "choices": [delta]}))
        if _truthy(form.get("stream_include_usage")):
            prompt_tokens = engine.encoder_frames(len(audio))
            usage = {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": result.num_tokens,
                "total_tokens": prompt_tokens + result.num_tokens,
            }
            await response.write(_sse({**base, "choices": [], "usage": usage}))
        await response.write(b"data: [DONE]\n\n")
        await response.write_eof()
        return response
    if response_format == "text":
        return web.Response(text=result.text, content_type="text/plain")
    seconds = math.ceil(len(audio) / engine.sample_rate)
    return web.json_response({"text": result.text, "usage": {"type": "duration", "seconds": seconds}})


async def health(request: web.Request) -> web.Response:
    return web.Response(status=200)


async def models(request: web.Request) -> web.Response:
    name = request.app[MODEL_NAME_KEY]
    return web.json_response(
        {"object": "list", "data": [{"id": name, "object": "model", "created": 0, "owned_by": "nemo"}]}
    )


async def stats(request: web.Request) -> web.Response:
    batcher: Batcher = request.app[BATCHER_KEY]
    queued = {str(k): len(v) for k, v in batcher.queues.items() if v}
    return web.json_response({"batches": batcher.batches, "clips": batcher.clips, "queued": queued})


def build_app(
    engine: StreamingEngine, served_model_name: str, max_batch_size: int, max_wait_s: float
) -> web.Application:
    app = web.Application(client_max_size=256 * 1024**2)
    app[ENGINE_KEY] = engine
    app[MODEL_NAME_KEY] = served_model_name
    app[TMP_DIR_KEY] = tempfile.mkdtemp(prefix="nemo_asr_server_")

    async def on_startup(app: web.Application) -> None:
        app[BATCHER_KEY] = Batcher(engine, max_batch_size, max_wait_s)
        app[BATCHER_KEY].start()

    async def on_cleanup(app: web.Application) -> None:
        await app[BATCHER_KEY].stop()
        shutil.rmtree(app[TMP_DIR_KEY], ignore_errors=True)

    app.on_startup.append(on_startup)
    app.on_cleanup.append(on_cleanup)
    app.router.add_post("/v1/audio/transcriptions", transcriptions)
    app.router.add_get("/health", health)
    app.router.add_get("/v1/models", models)
    app.router.add_get("/stats", stats)
    return app


def load_engine(
    model: str,
    revision: Optional[str] = None,
    cache_dir: Optional[str] = None,
    att_context_size: Optional[list[int]] = None,
    amp: bool = True,
    amp_dtype: str = "float16",
    device: str = "cuda:0",
    strip_lang_tags: bool = True,
    matmul_precision: str = "high",
) -> StreamingEngine:
    """Find or download the checkpoint named by ``model``, then load it for streaming inference."""
    return StreamingEngine(
        nemo_path=resolve_nemo_checkpoint(model, revision=revision, cache_dir=cache_dir),
        att_context_size=att_context_size,
        amp=amp,
        amp_dtype=amp_dtype,
        device=device,
        strip_lang_tags=strip_lang_tags,
        matmul_precision=matmul_precision,
    )


async def _serve_forever(app: web.Application, host: str, port: int, parent_pid: Optional[int] = None) -> None:
    # No signal handlers: run_server may run in a thread, where they cannot be installed.
    runner = web.AppRunner(app, access_log=None, handle_signals=False)
    await runner.setup()
    try:
        await web.TCPSite(runner, host, port).start()
        LOG.info("Serving %s at http://%s:%d/v1", app[MODEL_NAME_KEY], host, port)
        if parent_pid is None:
            await asyncio.Event().wait()
        # Started by a Gym model server: stop when it is gone, so the GPU is not held by an orphan.
        while os.getppid() == parent_pid:
            await asyncio.sleep(PARENT_CHECK_SECONDS)
        LOG.warning("Parent process %d is gone; stopping the server.", parent_pid)
    finally:
        await runner.cleanup()


def run_server(
    model: str,
    host: str,
    port: int,
    served_model_name: Optional[str] = None,
    max_batch_size: int = 128,
    max_wait_ms: float = 50.0,
    parent_pid: Optional[int] = None,
    **engine_kwargs: Any,
) -> None:
    """Load the model and serve it until the process ends, or until ``parent_pid`` is no longer its parent."""
    engine = load_engine(model, **engine_kwargs)
    app = build_app(engine, served_model_name or model, max_batch_size, max_wait_ms / 1000.0)
    asyncio.run(_serve_forever(app, host, port, parent_pid))


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--model", required=True, help="Hugging Face model id or URL, a .nemo file, or a folder holding one .nemo file"
    )
    parser.add_argument("--revision", help="Hugging Face revision (branch, tag or commit); default: main")
    parser.add_argument("--served-model-name", help="Model name clients send (default: --model)")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument(
        "--att-context-size",
        type=int,
        nargs=2,
        metavar=("LEFT", "RIGHT"),
        help="Left and right attention context in encoder frames (e.g. 56 3 = 320 ms chunks); "
        "default: the model's first configured value",
    )
    parser.add_argument("--max-batch-size", type=int, default=128, help="Clips per batch (one language per batch)")
    parser.add_argument("--max-wait-ms", type=float, default=50.0, help="Longest wait for a batch to fill")
    parser.add_argument("--no-amp", action="store_true", help="Disable autocast (the reference decode uses amp=True)")
    parser.add_argument("--amp-dtype", choices=["float16", "bfloat16"], default="float16")
    parser.add_argument(
        "--keep-lang-tags",
        action="store_true",
        help="Keep the <xx-XX> language tag the model appends (by default the server strips it, as a transcription "
        "API should return plain text)",
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--matmul-precision", default="high", choices=["highest", "high", "medium"])
    parser.add_argument("--log-level", default="INFO")
    parser.add_argument(
        "--parent-pid", type=int, help="Stop when this process is no longer the parent (set by app.py)"
    )
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> None:
    args = parse_args(argv)
    logging.basicConfig(level=args.log_level, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    try:
        _run_from_args(args)
    except KeyboardInterrupt:  # Gym stops its servers with SIGINT.
        LOG.info("Interrupted; server stopped.")


def _run_from_args(args: argparse.Namespace) -> None:
    run_server(
        model=args.model,
        host=args.host,
        port=args.port,
        served_model_name=args.served_model_name,
        max_batch_size=args.max_batch_size,
        max_wait_ms=args.max_wait_ms,
        parent_pid=args.parent_pid,
        revision=args.revision,
        att_context_size=args.att_context_size,
        amp=not args.no_amp,
        amp_dtype=args.amp_dtype,
        device=args.device,
        strip_lang_tags=not args.keep_lang_tags,
        matmul_precision=args.matmul_precision,
    )


if __name__ == "__main__":
    main()
