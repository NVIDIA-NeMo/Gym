# Source: https://github.com/NVIDIA-NeMo/Gym/blob/25e48058628ac6fc2c55e7008f0fe890fe929635/responses_api_agents/saas_bench_agent/benchmark_v11/saas_bench/browser_compaction.py; license Apache-2.0.
# Original NVIDIA extension revision: 9b8b72b0c8950a9eb5ca50a7d75f26e072c56130; source path: saas_bench/browser_compaction.py.
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# NVIDIA-qualified adaptations and byte identities are recorded in runtime-manifest.json.
"""Scoped Browser-Use 0.13.7 compaction correction for explicit eval profiles.

No SDK files, global SDK classes, raw responses or frozen campaigns are edited.
The adapter is installed on one message manager; GRPO/SDG without an eval token
profile retain their existing behavior.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from contextvars import ContextVar
from dataclasses import asdict
from pathlib import Path
from types import MethodType

from saas_bench.eval_token_settings import settings


SUMMARY_MAX_TOKENS = ContextVar("saas_compaction_request_max_tokens", default=None)


class InvalidSummary(ValueError):
    pass


def clean_summary(content, stop_reason):
    """Strip only complete leading reasoning blocks before enforcing any limit."""
    if stop_reason not in {"stop", "end_turn"}:
        raise InvalidSummary("Compaction response did not finish normally")
    if not isinstance(content, str):
        raise InvalidSummary("Compaction response has no text")
    result = content.strip()
    while True:
        match = re.match(r"<(think|thinking)>", result)
        if not match:
            break
        closing = f"</{match[1]}>"
        end = result.find(closing, match.end())
        if end < 0 or re.search(r"</?(?:think|thinking)>", result[match.end() : end]):
            raise InvalidSummary("Compaction reasoning is unclosed or nested")
        result = result[end + len(closing) :].lstrip()
    if not result or re.search(r"</?(?:think|thinking)>|</?tool_call\b", result):
        raise InvalidSummary("Compaction contains no usable plain-text summary")
    if result.startswith(("{", "[", "```")):
        raise InvalidSummary("Compaction returned JSON/action/markup instead of plain text")
    return result


class TokenCounter:
    """Use the serving tokenizer, never silently reinterpret characters as tokens."""

    def __init__(self, llm):
        self.llm = llm
        self.cache = {}

    async def __call__(self, text):
        digest = hashlib.sha256(text.encode()).hexdigest()
        if digest in self.cache:
            return self.cache[digest]
        base = (
            os.environ.get("SAAS_EVAL_TOKENIZER_BASE_URL")
            or os.environ.get("SAAS_WRAPPER_ACTOR_BASE_URL")
            or os.environ.get("NEMO_GYM_POLICY_BASE_URL")
            or os.environ.get("LLM_BASE_URL", "")
        ).rstrip("/")
        if base.endswith("/v1"):
            base = base[:-3]
        if not base:
            raise RuntimeError("Experimental compaction requires a serving /tokenize endpoint")
        key = (
            os.environ.get("SAAS_EVAL_TOKENIZER_API_KEY")
            or os.environ.get("NEMO_GYM_POLICY_API_KEY")
            or os.environ.get("LLM_API_KEY")
        )
        response = await self.llm._http_client.post(
            base + "/tokenize",
            json={
                "model": os.environ.get("SAAS_EVAL_TOKENIZER_MODEL")
                or os.environ.get("NEMO_GYM_POLICY_MODEL_NAME")
                or os.environ.get("LLM_MODEL", self.llm.model),
                "prompt": text,
            },
            headers={"Authorization": f"Bearer {key}"} if key else {},
            timeout=20,
        )
        response.raise_for_status()
        payload = response.json()
        count = payload.get("count")
        if not isinstance(count, int) or isinstance(count, bool):
            tokens = payload.get("tokens")
            count = len(tokens) if isinstance(tokens, list) else None
        if count is None or count < 0:
            raise RuntimeError("Serving tokenizer returned no valid token count")
        if len(self.cache) >= 16:
            self.cache.pop(next(iter(self.cache)))
        self.cache[digest] = count
        return count


def _message_text(message):
    text = getattr(message, "text", None)
    if isinstance(text, str):
        return text
    content = getattr(message, "content", "")
    if isinstance(content, str):
        return content
    return "\n".join(getattr(p, "text", "") for p in content or [])


def install(agent, llm, result_dir, *, token_counter=None):
    name = os.environ.get("SAAS_EVAL_TOKEN_SETTINGS")
    if not name:
        return None
    profile = settings(name)
    native_settings = getattr(agent.settings, "message_compaction", None)
    if not native_settings or not native_settings.enabled:
        return None  # Explicit training/runtime compaction=False is authoritative.
    manager = agent._message_manager
    if getattr(manager, "_saas_eval_compaction_installed", False):
        if manager._saas_eval_compaction_receipt["name"] != name:
            raise ValueError("Cannot change token settings inside an existing actor")
        return manager._saas_eval_compaction_receipt
    counter = token_counter or TokenCounter(llm)
    directory = Path(result_dir)
    directory.mkdir(parents=True, exist_ok=True)
    receipt = {
        **asdict(profile),
        "reasoning_removed_before_limits": True,
        "scope": "native_browser_actor",
        "summary_generation_budget_includes_reasoning": True,
        "trigger_measurement": "tokenized_prompt_text_plus_image_and_template_reserve"
        if profile.compaction_trigger_tokens
        else "history_characters",
    }
    if name == "experimental_chars":
        receipt.update(
            trigger_measurement="prompt_text_characters",
            approximate=True,
            characters_per_token_assumption=4,
            reserved_token_equivalent=8192,
        )
    (directory / "eval_token_settings.json").write_text(json.dumps(receipt, indent=2) + "\n")

    def event(**data):
        with (directory / "compaction_events.jsonl").open("a") as stream:
            stream.write(json.dumps({"profile": name, **data}) + "\n")

    async def maybe_compact(self, *, llm, settings, step_info=None):
        if not settings or not settings.enabled or step_info is None:
            return False
        if step_info.step_number - (self.state.last_compaction_step or 0) < profile.compact_every_n_steps:
            return False
        items = self.state.agent_history_items
        history = "\n".join(item.to_string() for item in items).strip()
        prompt_tokens = None
        if profile.compaction_trigger_tokens or name == "experimental_chars":
            # Rebuild history inside the previous state message. The new DOM is
            # obtained later in the SDK loop, so retain explicit image/template
            # headroom and record that this is a tokenized prompt estimate.
            parts = []
            for message in self.state.history.get_messages():
                part = _message_text(message)
                part = re.sub(
                    r"<agent_history>.*?</agent_history>",
                    lambda _: "<agent_history>" + self.agent_history_description + "</agent_history>",
                    part,
                    flags=re.S,
                )
                parts.append(part)
            # The SDK appends the dynamic action schema after state assembly.
            from browser_use.llm.schema import SchemaOptimizer

            schema = SchemaOptimizer.create_optimized_json_schema(
                agent.AgentOutput,
                remove_min_items=llm.remove_min_items_from_schema,
                remove_defaults=llm.remove_defaults_from_schema,
            )
            parts.append(str({"name": "agent_output", "strict": True, "schema": schema}))
            prompt_text = "\n".join(parts)
            # 4096 image tokens + 4096 template/state-drift headroom. This is a
            # real tokenizer count plus explicit reserves, not chars/token.
            if name == "experimental_chars":
                if len(prompt_text) < profile.compaction_trigger_chars:
                    return False
            else:
                prompt_tokens = await counter(prompt_text) + 8192
                if prompt_tokens < profile.compaction_trigger_tokens:
                    return False
        elif len(history) < profile.compaction_trigger_chars:
            return False
        from browser_use.llm.messages import SystemMessage, UserMessage

        sections = []
        if self.state.compacted_memory:
            sections.append(
                f"<previous_compacted_memory>\n{self.state.compacted_memory}\n</previous_compacted_memory>"
            )
        sections.append(f"<agent_history>\n{history}\n</agent_history>")
        if settings.include_read_state and self.state.read_state_description:
            sections.append(f"<read_state>\n{self.state.read_state_description}\n</read_state>")
        user = "\n\n".join(sections)
        if self.sensitive_data:
            user = self._filter_sensitive_data(UserMessage(content=user)).text
        limit = (
            f"{profile.summary_max_chars} characters"
            if profile.summary_max_chars
            else f"{profile.summary_output_tokens} tokens"
        )
        system = (
            "You are summarizing an agent run for prompt compaction.\n"
            "Capture task requirements, key facts, decisions, partial progress, errors, and next steps.\n"
            "Preserve important entities, values, URLs, and file paths.\n"
            "CRITICAL: Only mark a step as completed if you see explicit success confirmation in the history. "
            'If a step was started but not explicitly confirmed complete, mark it as "IN-PROGRESS". '
            "Never infer completion from context — only report what was confirmed.\n"
            "Return plain text only. Do not include tool calls or JSON."
            f" Keep under {limit} if possible."
        )
        scope = SUMMARY_MAX_TOKENS.set(profile.summary_output_tokens)
        try:
            response = await llm.ainvoke([SystemMessage(content=system), UserMessage(content=user)])
            summary = clean_summary(response.completion, response.stop_reason)
            if profile.summary_max_chars:
                # Legacy size behavior, but only AFTER separating reasoning.
                if len(summary) > profile.summary_max_chars:
                    if name == "experimental_chars":
                        raise InvalidSummary("Summary exceeds its approximate character budget")
                    summary = summary[: profile.summary_max_chars].rstrip() + "…"
            elif await counter(summary) > profile.summary_output_tokens:
                raise InvalidSummary("Summary exceeds its token budget")
        except Exception as exc:
            # Never replace good history with a capped/empty/malformed summary.
            event(
                event="summary_rejected",
                step=step_info.step_number,
                reason=type(exc).__name__,
                prompt_tokens=prompt_tokens,
            )
            return False
        finally:
            SUMMARY_MAX_TOKENS.reset(scope)
        # Commit only after the complete summary has passed validation.
        self.state.compacted_memory = summary
        self.state.compaction_count += 1
        self.state.last_compaction_step = step_info.step_number
        keep = profile.keep_last_items
        if len(items) > keep + 1:
            self.state.agent_history_items = [items[0]] + (items[-keep:] if keep else [])
        event(
            event="summary_committed",
            step=step_info.step_number,
            prompt_tokens=prompt_tokens,
            summary_chars=len(summary),
            summary_sha256=hashlib.sha256(summary.encode()).hexdigest(),
        )
        return True

    manager.maybe_compact_messages = MethodType(maybe_compact, manager)
    manager._saas_eval_compaction_installed = True
    manager._saas_eval_compaction_receipt = receipt
    return receipt
