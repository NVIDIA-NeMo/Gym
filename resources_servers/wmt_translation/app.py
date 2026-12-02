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
"""Generic machine-translation verifier for WMT-style benchmarks.

Two scoring layers:

  * ``verify()`` returns per-sample sentence-chrF and sentence-spBLEU, using
    chrF as the RL reward, plus optional per-rollout language-consistency
    (fraction of the generation detected as the target language). It does
    not call xCOMET. Language-consistency backends run synchronously
    in-process on CPU.
  * ``compute_metrics(tasks)`` groups rollouts by
    ``(source_language, target_language, rollout_index)``, computes
    corpus-chrF and corpus-spBLEU, fills missing per-row xCOMET-XXL scores
    with batched ``predict`` on the extra_gpu actor pool (checkpointing
    a configured rollout file after each wave), returns per-segment COMET
    scores through ``per_task_metrics`` for the run artifact, and aggregates COMET and
    language-consistency into per-pair + cross-pair means
    (``xx->xx``, ``<src>->xx``, ``xx->{tgt}``) with ``std_dev_across_runs``.
"""

from __future__ import annotations

import logging
import unicodedata
from collections import defaultdict
from typing import Any, Dict, List, Literal, Optional, Tuple

import ray
from fastapi import FastAPI
from in22_metrics import clean_in22_response, compute_in22_metrics, sentence_metrics
from language_consistency import LanguageConsistencyBackend, get_language_consistency_backend
from pydantic import Field, PrivateAttr
from sacrebleu import corpus_bleu as corpus_spbleu
from sacrebleu import corpus_chrf, sentence_chrf
from sacrebleu.metrics import BLEU

from nemo_gym.server_runtime import (
    BaseResourcesServerConfig,
    BaseRunRequest,
    BaseVerifyRequest,
    BaseVerifyResponse,
    SimpleResourcesServer,
)


LOG = logging.getLogger(__name__)


SPBLEU_TOKENIZER = "flores200"
BLEU_MIGRATION_WARNING = (
    "We switched from the default SacreBLEU tokenizer to the FLORES-200 SentencePiece tokenizer "
    'for computing BLEU. The new BLEU scores are reported as "spBLEU"—do NOT compare these spBLEU '
    "scores to prior BLEU scores reported by this benchmark in the past; they are not comparable. "
    "Also be very careful when comparing them to BLEU scores reported in papers or elsewhere: the "
    "tokenizer must be the same for the scores to be comparable. In general, we recommend using "
    "chrF instead of BLEU because it performs at least as well and requires no tokenization, so "
    "there is no chance of tokenizer mismatch."
)


def _normalize_for_scoring(text: str) -> str:
    """Canonicalize equivalent Unicode sequences before metric comparison."""
    return unicodedata.normalize("NFC", text)


# --- Thinking-preamble handling ---------------------------------------------
# Reasoning models emit a pre-answer reasoning preamble wrapped in
# <think>...</think>. vLLM's reasoning parser strips the opening <think>
# tag but keeps the closing </think>, so the raw response looks like
#   "We need to translate ... </think>\nProlog"
# We must drop the preamble before scoring so the reasoning text does not
# contaminate the translation metric.


def _strip_reasoning_preamble(text: str) -> str:
    """Remove a pre-answer reasoning preamble.

    Three cases:
      1. ``</think>`` present: return everything after the *last* occurrence
         (the actual answer, with the preamble dropped).
      2. ``<think>`` present but no ``</think>``: reasoning started but didn't
         close — the model truncated mid-reasoning. Return empty string so the
         rollout counts as no-answer.
      3. Neither tag present: no inline reasoning preamble (e.g., when the
         endpoint returned reasoning as a structured ``output[i].type="reasoning"``
         block and ``output_text`` already contains only the answer). Return
         the text unchanged.
    """
    if "</think>" in text:
        return text.rsplit("</think>", 1)[1].lstrip("\n")
    if "<think>" in text:
        return ""
    return text


# --- Request / response shapes ------------------------------------------------


class WmtTranslationResourcesServerConfig(BaseResourcesServerConfig):
    """Config for the wmt_translation resource server.

    Attributes:
        compute_comet: Run batched xCOMET-XXL inside ``compute_metrics``.
            Default True. Turn off for smoke tests or RL training runs where
            only local spBLEU/chrF scoring is needed.
        comet_model: HuggingFace repo or local COMET checkpoint path.
            HF repos are resolved via ``comet.download_model`` (cached under HF_HOME).
        comet_batch_size: Batch size passed to ``model.predict``.
        comet_num_shards: Number of CometActors to spawn — each loads
            xCOMET-XXL once and serves score requests from the persistent
            actor pool. Each actor requests one ``extra_gpu`` Ray resource,
            so the upper limit is the extra node(s)' GPU count.
        comet_use_worker_python: Use the Python environment of the Ray worker
            process instead of mirroring the resources-server Python. Enable
            when the worker node pre-installs the COMET runtime.
        language_consistency_backend: Backend used to compute a per-rollout
            language-consistency score in ``verify()``. ``None`` disables
            language-consistency scoring.
        language_consistency_warning_threshold: Emit an aggregation-time
            warning for each source-target pair whose mean language-consistency
            score is below this 0-100 threshold.
        strip_reasoning: When True, drop a ``<think>...</think>`` preamble
            before default-profile scoring.
        metric_profile: Select the default WMT metrics or the IN22 reference
            normalization, cleanup, and corpus metrics.
    """

    compute_comet: bool = True
    comet_model: str = "Unbabel/XCOMET-XXL"
    comet_batch_size: int = 16
    comet_num_shards: int = 8
    comet_use_worker_python: bool = False
    language_consistency_backend: Optional[str] = None
    language_consistency_warning_threshold: float = Field(default=50.0, ge=0.0, le=100.0)
    strip_reasoning: bool = True
    metric_profile: Literal["default", "in22"] = "default"


class WmtTranslationRunRequest(BaseRunRequest):
    text: str
    translation: str
    source_language: str
    target_language: str
    source_lang_name: Optional[str] = None
    target_lang_name: Optional[str] = None


class WmtTranslationVerifyRequest(WmtTranslationRunRequest, BaseVerifyRequest):
    pass


class WmtTranslationVerifyResponse(WmtTranslationVerifyRequest, BaseVerifyResponse):
    # Model's translation, post-strip-reasoning if enabled.
    generation: str
    # Per-sample sentence-chrF, useful as a dense RL reward.
    sentence_chrf: float
    # Per-sample sentence-spBLEU, reported alongside chrF for comparison.
    sentence_spbleu: Optional[float] = None
    # IN22-only dense diagnostics; official reporting uses corpus metrics.
    sentence_chrfpp: Optional[float] = None
    sentence_bleu: Optional[float] = None
    # Per-rollout xCOMET-XXL score (0–1). verify() leaves this unset;
    # compute_metrics() fills it in bulk for every generation, empty ones included.
    comet_score: Optional[float] = None
    # Per-rollout language-consistency score (0–1): fraction of the
    # generation attributed to the target language. 0.0 for empty or
    # wrong-language output; None when no language-consistency backend is
    # configured. Aggregated in compute_metrics().
    language_consistency_score: Optional[float] = None


# --- Ray COMET scoring --------------------------------------------------------


def _build_comet_actor_class(use_worker_python: bool = False):
    """Build the persistent CometActor class.

    Each actor is a Ray actor that loads xCOMET-XXL once in ``__init__`` and
    serves score requests from the resident model — no per-call cold load.
    A pool of N actors (one per GPU on the extra_gpu node) is built lazily on
    the first ``compute_metrics()`` call that has unscored rows. Built lazily
    so importing this module doesn't require Ray to already be initialized.
    """
    import os
    import shutil
    import socket
    import sys
    import uuid
    from pathlib import Path

    env_vars = {
        # Keep CUDA_VISIBLE_DEVICES untouched: when an extra node joins Ray
        # with --num-gpus=0 to hide GPUs from accounting, Ray would zero out
        # CUDA_VISIBLE_DEVICES on the actor. We need physical GPUs visible.
        "RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES": "1",
    }
    # Propagate HF_HOME so actors find the cache populated by the
    # benchmark prepare step. Other HF env vars (HF_HUB_OFFLINE,
    # HF_TOKEN, etc.) are inherited from the parent process — we don't
    # need to override since the prepared cache makes runtime fully
    # offline.
    if os.environ.get("HF_HOME"):
        env_vars["HF_HOME"] = os.environ["HF_HOME"]

    runtime_env = {"env_vars": env_vars}
    if not use_worker_python:
        # Cross-node Python setup. The server's venv python may be a symlink into
        # a container-local uv install dir that doesn't exist on remote Ray
        # workers. Mirror the relocatable uv Python to a shared path.
        venv_python = Path(sys.executable).resolve()
        if not venv_python.exists():
            raise RuntimeError(
                f"Server-side sys.executable doesn't exist? {venv_python}. "
                "Expected the venv's python to resolve into the local uv install."
            )
        uv_python_root = venv_python.parent.parent
        cache_root = Path(os.environ.get("WMT_TRANSLATION_COMET_PY_CACHE", "/opt/Gym/.cache/comet-python"))
        mirrored_python_root = cache_root / uv_python_root.name
        mirrored_python_bin = mirrored_python_root / "bin" / venv_python.name
        if not mirrored_python_bin.exists():
            LOG.info(
                "Mirroring uv Python install %s -> %s for cross-node Ray tasks",
                uv_python_root,
                mirrored_python_root,
            )
            mirrored_python_root.parent.mkdir(parents=True, exist_ok=True)
            # Stage per-writer; a shared staging path races on rmtree and on the final rename.
            tmp: Path = (
                mirrored_python_root.parent
                / f".{mirrored_python_root.name}.tmp.{socket.gethostname()}.{os.getpid()}.{uuid.uuid4().hex[:8]}"
            )
            try:
                shutil.copytree(uv_python_root, tmp, symlinks=True)
                try:
                    tmp.rename(mirrored_python_root)
                except OSError:
                    # Another builder won the publish; adopt their mirror if it's valid, else re-raise.
                    if not mirrored_python_bin.exists():
                        raise
            finally:
                if tmp.exists():
                    shutil.rmtree(tmp, ignore_errors=True)
        venv_dir = Path(sys.executable).parent.parent
        site_packages = venv_dir / "lib" / "python3.12" / "site-packages"
        env_vars["PYTHONPATH"] = f"{site_packages}:{os.environ.get('PYTHONPATH', '')}"
        runtime_env["py_executable"] = str(mirrored_python_bin)

    # Schedule on the dedicated COMET node via the custom `extra_gpu` Ray
    # resource. num_gpus=0 because the node hides its GPUs from Ray accounting
    # (advertising them under `extra_gpu` instead); the env_vars flag above
    # preserves physical CUDA_VISIBLE_DEVICES so torch can see them.
    @ray.remote(
        num_gpus=0,
        resources={"extra_gpu": 1},
        runtime_env=runtime_env,
    )
    class _CometActor:  # pragma: no cover - needs live Ray cluster + CUDA + unbabel-comet checkpoint
        def __init__(self, gpu_idx: int, model_name: str):
            import torch
            from comet import download_model, load_from_checkpoint

            assert torch.cuda.is_available(), (
                "wmt_translation CometActor requires CUDA. Expected to land on "
                "the extra_gpu node via the custom Ray resource."
            )
            num_devices = torch.cuda.device_count()
            assert num_devices > 0, "No CUDA devices visible to the actor."
            self._gpu_idx = gpu_idx
            # Pin this actor to a specific GPU. Without this every actor
            # defaults to cuda:0 and OOMs (8 × 10B-param xCOMET would need
            # ~320 GB on the first GPU alone).
            self._device = f"cuda:{gpu_idx % num_devices}"
            self._lightning_devices = [gpu_idx % num_devices]

            # Both download_model() and load_from_checkpoint() resolve
            # from the HF cache populated by the benchmark prepare step
            # (see benchmarks/wmt24pp/prepare.py:prefetch_translation_models).
            # If the cache is missing, this falls back to fetching from
            # HF Hub at startup, subject to HF_HUB_OFFLINE.
            LOG.info("CometActor[%d]: loading %s on %s", gpu_idx, model_name, self._device)
            ckpt_path = model_name if model_name.startswith("/") else download_model(model_name)
            self._model = load_from_checkpoint(ckpt_path)
            self._model.to(self._device).eval()
            LOG.info("CometActor[%d]: ready", gpu_idx)

        def ping(self) -> bool:
            """Cheap readiness probe — server uses this to fail-fast at startup."""
            return True

        def score(self, triples: List[Tuple[str, str, str]], batch_size: int) -> List[float]:
            import os

            os.chdir("/tmp")
            data = [{"src": s, "mt": m, "ref": r} for s, m, r in triples]
            result = self._model.predict(data, batch_size=batch_size, devices=self._lightning_devices)
            return list(result.scores)

    return _CometActor


# --- Server -------------------------------------------------------------------


class WmtTranslationResourcesServer(SimpleResourcesServer):
    ray_enabled = True
    config: WmtTranslationResourcesServerConfig

    # COMET actor pool state — populated lazily during compute_metrics() so
    # actor creation happens after Ray is fully up and `extra_gpu` is
    # advertised. Pydantic PrivateAttr keeps these out of the config schema.
    _comet_actors: List[Any] = PrivateAttr(default_factory=list)
    _comet_init_attempted: bool = PrivateAttr(default=False)
    # Constructing the FLORES-200 tokenizer loads its SentencePiece model from
    # disk. Keep one metric instance per server instead of repeating that work
    # for every verify() call.
    _sentence_spbleu_metric: Optional[BLEU] = PrivateAttr(default=None)
    # Backend loading may import heavyweight dependencies such as GlotLID.
    # Resolve the configured backend once per server and reuse it.
    _language_consistency_backend: Optional[LanguageConsistencyBackend] = PrivateAttr(default=None)

    def setup_webserver(self) -> FastAPI:
        if self.config.metric_profile == "default":
            LOG.warning(BLEU_MIGRATION_WARNING)
        return super().setup_webserver()

    def _ensure_comet_actors(self) -> None:
        """Initialize the persistent COMET actor pool on first use.

        Lazy on purpose: the resources server may start before the Ray
        cluster has fully stood up (head + workers join asynchronously).
        Deferring actor creation until aggregate scoring also keeps COMET off
        the rollout-generation path.
        """
        if self._comet_init_attempted:
            return
        self._comet_init_attempted = True

        actor_class = _build_comet_actor_class(use_worker_python=self.config.comet_use_worker_python)
        n = max(1, self.config.comet_num_shards)
        actors = [actor_class.remote(gpu_idx=i, model_name=self.config.comet_model) for i in range(n)]
        # Block for actor readiness so init failures surface here instead
        # of stalling aggregate scoring. xCOMET-XXL cold-load takes ~60s; a large fraction
        # of the budget is consumed by HF 429 retry backoff.
        pings = [a.ping.remote() for a in actors]
        ready, _not_ready = ray.wait(pings, num_returns=n, timeout=300.0)
        # Tolerate partial failure: if some actors exhaust their HF 429 retry
        # budget while others succeed, drop the dead ones and run with the
        # survivors. A reduced pool just scores more slowly.
        ready_actors: List[Any] = []
        for actor, fut in zip(actors, pings):
            if fut not in ready:
                continue
            try:
                ray.get(fut)
                ready_actors.append(actor)
            except Exception:
                LOG.exception("CometActor failed init, dropping from pool")
        if not ready_actors:
            raise RuntimeError(
                f"0/{n} CometActors ready after 300s — check Ray cluster has extra_gpu "
                f"nodes available and HF Hub is reachable."
            )
        self._comet_actors = ready_actors
        if len(ready_actors) < n:
            LOG.warning(
                "COMET pool: %d/%d actors ready (%d failed init); running with reduced pool",
                len(ready_actors),
                n,
                n - len(ready_actors),
            )
        else:
            LOG.info("COMET pool: %d actors ready", n)

    def _score_sentence_spbleu(self, generation: str, reference: str) -> float:
        """Score one sentence while reusing the FLORES-200 tokenizer."""
        if self._sentence_spbleu_metric is None:
            self._sentence_spbleu_metric = BLEU(
                tokenize=SPBLEU_TOKENIZER,
                effective_order=True,
            )
        return self._sentence_spbleu_metric.sentence_score(generation, [reference]).score

    def _get_language_consistency_backend(self) -> Optional[LanguageConsistencyBackend]:
        """Resolve and cache the configured language-consistency backend."""
        backend_name = self.config.language_consistency_backend
        if backend_name is None:
            return None
        if self._language_consistency_backend is None:
            self._language_consistency_backend = get_language_consistency_backend(backend_name)
        return self._language_consistency_backend

    async def verify(self, body: WmtTranslationVerifyRequest) -> WmtTranslationVerifyResponse:
        """Clean and score one translation using the configured metric profile."""
        language_consistency_backend = self._get_language_consistency_backend()
        raw = body.response.output_text or ""
        if self.config.metric_profile == "in22":
            generation = clean_in22_response(raw)
        else:
            # Drop the reasoning preamble before scoring the actual translation.
            if self.config.strip_reasoning:
                raw = _strip_reasoning_preamble(raw)
            generation = raw.strip()
        if not generation:
            return WmtTranslationVerifyResponse(
                **body.model_dump(),
                reward=0.0,
                generation="",
                sentence_chrf=0.0,
                sentence_spbleu=(0.0 if self.config.metric_profile == "default" else None),
                sentence_chrfpp=(0.0 if self.config.metric_profile == "in22" else None),
                sentence_bleu=(0.0 if self.config.metric_profile == "in22" else None),
                # Empty output is genuinely 0% target language.
                language_consistency_score=(0.0 if language_consistency_backend is not None else None),
            )

        sentence_chrfpp_score = None
        sentence_bleu_score = None
        sentence_spbleu_score = None
        if self.config.metric_profile == "in22":
            sentence_chrf_score, sentence_chrfpp_score, sentence_bleu_score = sentence_metrics(
                body.translation,
                generation,
                body.target_language,
            )
        else:
            normalized_generation = _normalize_for_scoring(generation)
            normalized_reference = _normalize_for_scoring(body.translation)
            # sentence_chrf returns a CHRFScore; .score is 0-100.
            sentence_chrf_score = sentence_chrf(normalized_generation, [normalized_reference]).score
            # Sentence spBLEU uses the FLORES-200 SentencePiece tokenizer.
            sentence_spbleu_score = self._score_sentence_spbleu(
                normalized_generation,
                normalized_reference,
            )
        # Normalize to [0, 1] so the "reward" field stays conventional.
        reward = sentence_chrf_score / 100.0

        language_consistency_score: Optional[float] = None
        if language_consistency_backend is not None:
            language_consistency_score = language_consistency_backend(
                generation,
                body.target_language,
            )

        return WmtTranslationVerifyResponse(
            **body.model_dump(),
            reward=reward,
            generation=generation,
            sentence_chrf=sentence_chrf_score,
            sentence_spbleu=sentence_spbleu_score,
            sentence_chrfpp=sentence_chrfpp_score,
            sentence_bleu=sentence_bleu_score,
            comet_score=None,
            language_consistency_score=language_consistency_score,
        )

    # --- COMET aggregation ----------------------------------------------------

    def _collect_per_row_comet(
        self,
        tasks: List[List[Dict[str, Any]]],
        max_k: int,
        comet_per_pair: Dict[Tuple[str, str], List[List[float]]],
    ) -> None:
        """Bucket per-row ``comet_score`` values by language pair and rollout."""
        for task_rollouts in tasks:
            for k, rollout in enumerate(task_rollouts):
                if k >= max_k:
                    break
                score = rollout.get("comet_score")
                if score is None:
                    continue
                src = rollout.get("source_language")
                tgt = rollout.get("target_language")
                if not src or not tgt:
                    continue
                comet_per_pair[(src, tgt)][k].append(float(score))

    def _collect_per_row_language_consistency(
        self,
        tasks: List[List[Dict[str, Any]]],
        max_k: int,
        language_consistency_per_pair: Dict[Tuple[str, str], List[List[float]]],
    ) -> None:
        """Read per-row ``language_consistency_score`` from rollout dicts and bucket by pair/k.

        verify() computes language_consistency_score in-process and stores it on each rollout
        response, so by compute_metrics() the scores are already in ``tasks``.
        This method just buckets them.
        """
        for task_rollouts in tasks:
            for k, rollout in enumerate(task_rollouts):
                if k >= max_k:
                    break
                score = rollout.get("language_consistency_score")
                if score is None:
                    continue
                src = rollout.get("source_language")
                tgt = rollout.get("target_language")
                if not src or not tgt:
                    continue
                language_consistency_per_pair[(src, tgt)][k].append(float(score))

    # --- Aggregate metrics ---------------------------------------------------

    def _checkpoint_comet_scores(self, tasks):
        import json
        import os
        from pathlib import Path

        raw = os.environ.get("WMT_COMET_CHECKPOINT_JSONL")
        path = Path(raw) if raw else Path("/results/evaluator_rollouts.jsonl")
        if not path.exists():
            return
        by_key = {}
        for task_rollouts in tasks:
            for rollout in task_rollouts:
                if "_ng_task_index" not in rollout:
                    continue
                score = rollout.get("comet_score")
                if score is None:
                    continue
                key = (rollout["_ng_task_index"], rollout.get("_ng_rollout_index", 0))
                by_key[key] = float(score)
        tmp = path.with_name(path.name + ".comet_tmp")
        with path.open() as inf, tmp.open("w") as out:
            for line in inf:
                row = json.loads(line)
                key = (row.get("_ng_task_index"), row.get("_ng_rollout_index", 0))
                if key in by_key:
                    row["comet_score"] = by_key[key]
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
        tmp.replace(path)
        LOG.info("COMET checkpointed %d scores to %s", len(by_key), path)

    def _score_missing_comet(self, tasks):
        if not self.config.compute_comet:
            return
        need = []
        for task_rollouts in tasks:
            for rollout in task_rollouts:
                # Empty generations are scored too, so they stay in the COMET mean as in spBLEU/chrF.
                if rollout.get("comet_score") is None:
                    need.append(rollout)
        if not need:
            return
        self._ensure_comet_actors()
        if not self._comet_actors:
            raise RuntimeError("COMET actor pool empty after _ensure_comet_actors")
        batch_size = max(1, self.config.comet_batch_size)
        n_actors = len(self._comet_actors)
        wave_span = batch_size * n_actors
        n_need = len(need)
        n_waves = (n_need + wave_span - 1) // wave_span
        for wave_i in range(n_waves):
            wave_start = wave_i * wave_span
            wave_end = min(n_need, wave_start + wave_span)
            futures = []
            wave_chunks = []
            actor_i = 0
            chunk_start = wave_start
            while chunk_start < wave_end:
                chunk_end = min(wave_end, chunk_start + batch_size)
                chunk = need[chunk_start:chunk_end]
                triples = [
                    (
                        str(row.get("text") or ""),
                        str(row.get("generation") or ""),
                        str(row.get("translation") or ""),
                    )
                    for row in chunk
                ]
                futures.append(self._comet_actors[actor_i].score.remote(triples, batch_size))
                wave_chunks.append(chunk)
                actor_i += 1
                chunk_start = chunk_end
            results = ray.get(futures)
            if len(results) != len(wave_chunks):
                raise RuntimeError(f"COMET wave returned {len(results)} actor results for {len(wave_chunks)} chunks")
            for chunk, scores in zip(wave_chunks, results):
                if scores is None:
                    raise RuntimeError(f"COMET predict returned None for {len(chunk)} triples")
                if len(scores) != len(chunk):
                    raise RuntimeError(f"COMET predict length mismatch: expected {len(chunk)} got {len(scores)}")
                for rollout, score in zip(chunk, scores):
                    rollout["comet_score"] = float(score)
            self._checkpoint_comet_scores(tasks)
            LOG.info(
                "COMET batched predict wave=%d/%d n=%d remaining=%d configured_batch_size=%d actors=%d",
                wave_i + 1,
                n_waves,
                wave_end - wave_start,
                n_need - wave_end,
                batch_size,
                n_actors,
            )

    def compute_metrics(self, tasks: List[List[Dict[str, Any]]]) -> Dict[str, Any]:
        """Compute corpus metrics and cross-language aggregates.

        The default profile emits these keys; the IN22 profile emits the
        corresponding lowercase ``chrf``, ``chrf++``, and ``bleu`` keys.

        Output keys:

          <src>-><tgt>/chrF                 (mean across rollouts)
          <src>-><tgt>/chrF_std_dev_across_runs
          <src>-><tgt>/spBLEU                 (mean across rollouts)
          <src>-><tgt>/spBLEU_std_dev_across_runs
          <src>-><tgt>/comet                (mean across rollouts)
          <src>-><tgt>/comet_std_dev_across_runs
          <src>-><tgt>/language_consistency                 (mean across rollouts)
          <src>-><tgt>/language_consistency_std_dev_across_runs
          <src>->xx/chrF  xx->xx/chrF  xx-><tgt>/chrF   (aggregations)
          ... same with /spBLEU, /comet, and /language_consistency
        """
        if not tasks:
            return {}
        if self.config.metric_profile == "in22":
            return compute_in22_metrics(tasks)

        if self.config.compute_comet:
            self._score_missing_comet(tasks)

        # 1. Bucket rollouts by (src, tgt) × rollout index. Use the MIN
        # rollouts-per-task as the bucket count so every bucket is
        # comparably sized (one fully-covered sample per task).
        rollout_counts = [len(r) for r in tasks]
        max_k = min(rollout_counts) if rollout_counts else 0

        per_pair_runs: Dict[Tuple[str, str], List[List[Tuple[str, str]]]] = defaultdict(
            lambda: [list() for _ in range(max_k)]
        )

        any_comet_rows = False
        any_language_consistency_rows = False
        for task_rollouts in tasks:
            for k, rollout in enumerate(task_rollouts):
                if k >= max_k:
                    break
                src = rollout.get("source_language")
                tgt = rollout.get("target_language")
                if not src or not tgt:
                    continue
                ref = rollout.get("translation") or ""
                mt = rollout.get("generation") or ""
                per_pair_runs[(src, tgt)][k].append((mt, ref))
                if self.config.compute_comet and rollout.get("comet_score") is not None:
                    any_comet_rows = True
                if (
                    self.config.language_consistency_backend is not None
                    and rollout.get("language_consistency_score") is not None
                ):
                    any_language_consistency_rows = True

        # 2. Per-(src, tgt) corpus chrF and spBLEU per rollout.
        chrf_per_pair: Dict[Tuple[str, str], List[float]] = {}
        spbleu_per_pair: Dict[Tuple[str, str], List[float]] = {}
        for (src, tgt), runs in per_pair_runs.items():
            chrf_per_run = []
            spbleu_per_run = []
            for run in runs:
                if not run:
                    continue
                preds = [_normalize_for_scoring(mt) for mt, _ in run]
                refs = [_normalize_for_scoring(ref) for _, ref in run]
                chrf_per_run.append(corpus_chrf(preds, [refs]).score)
                spbleu_per_run.append(corpus_spbleu(preds, [refs], tokenize=SPBLEU_TOKENIZER).score)
            chrf_per_pair[(src, tgt)] = chrf_per_run
            spbleu_per_pair[(src, tgt)] = spbleu_per_run

        # 3. COMET aggregation: bucket the per-row values that
        # _score_missing_comet() or a resumed rollout already populated.
        comet_per_pair: Dict[Tuple[str, str], List[List[float]]] = defaultdict(lambda: [list() for _ in range(max_k)])
        if self.config.compute_comet and any_comet_rows:
            self._collect_per_row_comet(tasks=tasks, max_k=max_k, comet_per_pair=comet_per_pair)

        # Per-rollout-index mean COMET per (pair, k), then averaged across k.
        comet_mean_per_pair: Dict[Tuple[str, str], List[float]] = {}
        for pair_key, per_run in comet_per_pair.items():
            means = []
            for run_scores in per_run:
                if run_scores:
                    means.append(100.0 * sum(run_scores) / len(run_scores))
            comet_mean_per_pair[pair_key] = means

        # 3b. Language-consistency aggregation: bucket the per-row
        # language_consistency_score values that verify() populated in-process.
        language_consistency_per_pair: Dict[Tuple[str, str], List[List[float]]] = defaultdict(
            lambda: [list() for _ in range(max_k)]
        )
        if self.config.language_consistency_backend is not None and any_language_consistency_rows:
            self._collect_per_row_language_consistency(
                tasks=tasks,
                max_k=max_k,
                language_consistency_per_pair=language_consistency_per_pair,
            )

        # Per-rollout-index mean language-consistency score per (pair, k), then averaged across k.
        language_consistency_mean_per_pair: Dict[Tuple[str, str], List[float]] = {}
        for pair_key, per_run in language_consistency_per_pair.items():
            means = []
            for run_scores in per_run:
                if run_scores:
                    means.append(100.0 * sum(run_scores) / len(run_scores))
            language_consistency_mean_per_pair[pair_key] = means

        # 4. Build output dict with per-pair + cross-pair aggregations.
        metrics: Dict[str, Any] = {}
        all_pairs = sorted(per_pair_runs.keys())

        def _mean_std(values: List[float]) -> Tuple[float, float]:
            if not values:
                return (0.0, 0.0)
            n = len(values)
            mean = sum(values) / n
            if n < 2:
                return (mean, 0.0)
            var = sum((v - mean) ** 2 for v in values) / n  # population std
            return (mean, var**0.5)

        # Per-pair
        low_language_consistency_pairs: List[Tuple[float, str, str]] = []
        for src, tgt in all_pairs:
            pair_label = f"{src}->{tgt}"
            chrf_runs = chrf_per_pair.get((src, tgt), [])
            m, s = _mean_std(chrf_runs)
            metrics[f"{pair_label}/chrF"] = m
            metrics[f"{pair_label}/chrF_std_dev_across_runs"] = s

            spbleu_runs = spbleu_per_pair.get((src, tgt), [])
            m, s = _mean_std(spbleu_runs)
            metrics[f"{pair_label}/spBLEU"] = m
            metrics[f"{pair_label}/spBLEU_std_dev_across_runs"] = s

            if self.config.compute_comet:
                comet_runs = comet_mean_per_pair.get((src, tgt), [])
                if comet_runs:
                    cm, cs = _mean_std(comet_runs)
                    metrics[f"{pair_label}/comet"] = cm
                    metrics[f"{pair_label}/comet_std_dev_across_runs"] = cs

            if self.config.language_consistency_backend is not None:
                language_consistency_runs = language_consistency_mean_per_pair.get((src, tgt), [])
                if language_consistency_runs:
                    lm, ls = _mean_std(language_consistency_runs)
                    metrics[f"{pair_label}/language_consistency"] = lm
                    metrics[f"{pair_label}/language_consistency_std_dev_across_runs"] = ls
                    if lm < self.config.language_consistency_warning_threshold:
                        low_language_consistency_pairs.append((lm, src, tgt))

        if low_language_consistency_pairs:
            threshold = self.config.language_consistency_warning_threshold
            pair_scores = "\n".join(
                f"  {src} -> {tgt}: {score:.1f}" for score, src, tgt in sorted(low_language_consistency_pairs)
            )
            LOG.warning(
                "Warning - the following language pairs had language consistency scores < %.1f, "
                "indicating the model is likely generating in the wrong language:\n%s",
                threshold,
                pair_scores,
            )

        # Aggregations: xx->xx, <src>->xx, xx->{tgt}. For each, average per-run
        # metric across the contributing pairs first, then average across runs.
        def _aggregate(pair_filter) -> Dict[str, List[float]]:
            """Return per-run spBLEU/chrF/COMET/language-consistency aggregates."""
            filtered_pairs = [p for p in all_pairs if pair_filter(p)]
            if not filtered_pairs:
                return {"spbleu": [], "chrf": [], "comet": [], "language_consistency": []}
            # Align rollout-index across pairs: take the min number of rollouts
            # present across the pairs so we don't average over missing runs.
            min_runs = min(len(chrf_per_pair.get(p, [])) for p in filtered_pairs)
            chrf_runs = []
            for k in range(min_runs):
                per_pair_k = [chrf_per_pair[p][k] for p in filtered_pairs if k < len(chrf_per_pair[p])]
                if per_pair_k:
                    chrf_runs.append(sum(per_pair_k) / len(per_pair_k))

            spbleu_min = min(len(spbleu_per_pair.get(p, [])) for p in filtered_pairs)
            spbleu_runs = []
            for k in range(spbleu_min):
                per_pair_k = [spbleu_per_pair[p][k] for p in filtered_pairs if k < len(spbleu_per_pair[p])]
                if per_pair_k:
                    spbleu_runs.append(sum(per_pair_k) / len(per_pair_k))

            comet_runs: List[float] = []
            if self.config.compute_comet:
                comet_min = min(
                    (len(comet_mean_per_pair.get(p, [])) for p in filtered_pairs),
                    default=0,
                )
                for k in range(comet_min):
                    per_pair_k = [
                        comet_mean_per_pair[p][k] for p in filtered_pairs if k < len(comet_mean_per_pair.get(p, []))
                    ]
                    if per_pair_k:
                        comet_runs.append(sum(per_pair_k) / len(per_pair_k))

            language_consistency_runs: List[float] = []
            if self.config.language_consistency_backend is not None:
                language_consistency_min = min(
                    (len(language_consistency_mean_per_pair.get(p, [])) for p in filtered_pairs),
                    default=0,
                )
                for k in range(language_consistency_min):
                    per_pair_k = [
                        language_consistency_mean_per_pair[p][k]
                        for p in filtered_pairs
                        if k < len(language_consistency_mean_per_pair.get(p, []))
                    ]
                    if per_pair_k:
                        language_consistency_runs.append(sum(per_pair_k) / len(per_pair_k))

            return {
                "spbleu": spbleu_runs,
                "chrf": chrf_runs,
                "comet": comet_runs,
                "language_consistency": language_consistency_runs,
            }

        src_langs = sorted({p[0] for p in all_pairs})
        tgt_langs = sorted({p[1] for p in all_pairs})

        # xx->xx (global)
        agg = _aggregate(lambda p: True)
        m, s = _mean_std(agg["chrf"])
        metrics["xx->xx/chrF"] = m
        metrics["xx->xx/chrF_std_dev_across_runs"] = s
        m, s = _mean_std(agg["spbleu"])
        metrics["xx->xx/spBLEU"] = m
        metrics["xx->xx/spBLEU_std_dev_across_runs"] = s
        if agg["comet"]:
            m, s = _mean_std(agg["comet"])
            metrics["xx->xx/comet"] = m
            metrics["xx->xx/comet_std_dev_across_runs"] = s
        if agg["language_consistency"]:
            m, s = _mean_std(agg["language_consistency"])
            metrics["xx->xx/language_consistency"] = m
            metrics["xx->xx/language_consistency_std_dev_across_runs"] = s

        # <src>->xx and xx-><tgt>
        for src in src_langs:
            agg = _aggregate(lambda p, _s=src: p[0] == _s)
            m, s = _mean_std(agg["chrf"])
            metrics[f"{src}->xx/chrF"] = m
            metrics[f"{src}->xx/chrF_std_dev_across_runs"] = s
            m, s = _mean_std(agg["spbleu"])
            metrics[f"{src}->xx/spBLEU"] = m
            metrics[f"{src}->xx/spBLEU_std_dev_across_runs"] = s
            if agg["comet"]:
                m, s = _mean_std(agg["comet"])
                metrics[f"{src}->xx/comet"] = m
                metrics[f"{src}->xx/comet_std_dev_across_runs"] = s
            if agg["language_consistency"]:
                m, s = _mean_std(agg["language_consistency"])
                metrics[f"{src}->xx/language_consistency"] = m
                metrics[f"{src}->xx/language_consistency_std_dev_across_runs"] = s
        for tgt in tgt_langs:
            agg = _aggregate(lambda p, _t=tgt: p[1] == _t)
            m, s = _mean_std(agg["chrf"])
            metrics[f"xx->{tgt}/chrF"] = m
            metrics[f"xx->{tgt}/chrF_std_dev_across_runs"] = s
            m, s = _mean_std(agg["spbleu"])
            metrics[f"xx->{tgt}/spBLEU"] = m
            metrics[f"xx->{tgt}/spBLEU_std_dev_across_runs"] = s
            if agg["comet"]:
                m, s = _mean_std(agg["comet"])
                metrics[f"xx->{tgt}/comet"] = m
                metrics[f"xx->{tgt}/comet_std_dev_across_runs"] = s
            if agg["language_consistency"]:
                m, s = _mean_std(agg["language_consistency"])
                metrics[f"xx->{tgt}/language_consistency"] = m
                metrics[f"xx->{tgt}/language_consistency_std_dev_across_runs"] = s

        # The resources server may not share a filesystem with the evaluation client.
        # Return scores through the aggregation response so the client saves them with
        # the run even when the optional per-wave checkpoint cannot be written.
        if self.config.compute_comet:
            metrics["per_task_metrics"] = [
                {
                    "_ng_task_index": task_rollouts[0].get("_ng_task_index", 0),
                    "comet_scores": [
                        {
                            "_ng_rollout_index": rollout.get("_ng_rollout_index", 0),
                            "source_language": rollout.get("source_language"),
                            "target_language": rollout.get("target_language"),
                            "comet_score": float(rollout["comet_score"]),
                        }
                        for rollout in task_rollouts
                        if rollout.get("comet_score") is not None
                    ],
                }
                for task_rollouts in tasks
                if task_rollouts
            ]

        return metrics

    def get_key_metrics(self, agent_metrics: Dict[str, Any]) -> Dict[str, Any]:
        """Headline metrics: global + per-source aggregations."""
        keys_of_interest = (
            "xx->xx/chrF",
            "xx->xx/spBLEU",
            "xx->xx/comet",
            "xx->xx/language_consistency",
            "en->xx/chrF",
            "en->xx/spBLEU",
            "en->xx/comet",
            "en->xx/language_consistency",
            "eng_Latn->xx/chrF",
            "eng_Latn->xx/spBLEU",
            "eng_Latn->xx/comet",
            "eng_Latn->xx/language_consistency",
            "xx->xx/chrf",
            "xx->xx/chrf++",
            "xx->xx/bleu",
            "en->xx/chrf",
            "en->xx/chrf++",
            "en->xx/bleu",
            "xx->en/chrf",
            "xx->en/chrf++",
            "xx->en/bleu",
        )
        return {k: agent_metrics[k] for k in keys_of_interest if k in agent_metrics}


if __name__ == "__main__":
    WmtTranslationResourcesServer.run_webserver()
