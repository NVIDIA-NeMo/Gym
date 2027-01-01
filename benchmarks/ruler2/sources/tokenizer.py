# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0


import hashlib
import os
from bisect import bisect_right
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import List

from tenacity import (
    retry,
    stop_after_attempt,
    wait_fixed,
    wait_random,
)


def select_tokenizer(tokenizer_type, tokenizer_path):
    if tokenizer_type == "hf":
        return HFTokenizer(model_path=tokenizer_path)
    elif tokenizer_type == "openai":
        return OpenAITokenizer(model_path=tokenizer_path)
    elif tokenizer_type == "gemini":
        return GeminiTokenizer(model_path=tokenizer_path)
    else:
        raise ValueError(f"Unknown tokenizer_type {tokenizer_type}")


class HFTokenizer:
    """
    Tokenizer from HF models
    """

    supports_exact_token_count: bool = True

    def __init__(self, model_path) -> None:
        from transformers import AutoTokenizer

        self.model_path = str(model_path)
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        # True only when the HF tokenizer provides an explicit chat_template for role-framed rendering.
        self.supports_exact_rendered_count: bool = bool(getattr(self.tokenizer, "chat_template", None))

    def text_to_tokens(self, text: str) -> List[str]:
        tokens = self.tokenizer.tokenize(text)
        return tokens

    def tokens_to_text(self, tokens: List[int]) -> str:
        text = self.tokenizer.convert_tokens_to_string(tokens)
        return text

    def count_tokens(self, text: str) -> int:
        """Return raw token count via encode() (allocates token-ID list, avoids string-token list)."""
        return len(self.tokenizer.encode(text, add_special_tokens=False))

    def render_chat_text(self, messages: Sequence[Mapping[str, str]]) -> str:
        """Render role-framed chat text using the tokenizer's chat_template."""
        if not self.supports_exact_rendered_count:
            raise ValueError(
                f"HFTokenizer({self.model_path!r}) has no chat_template (supports_exact_rendered_count=False); "
                "cannot perform exact role-framed rendered token counting."
            )
        try:
            rendered = self.tokenizer.apply_chat_template(
                list(messages),
                tokenize=False,
                add_generation_prompt=True,
            )
        except ImportError as exc:
            raise RuntimeError(
                "HFTokenizer has a chat_template; install jinja2 to render and count chat tokens."
            ) from exc
        if not isinstance(rendered, str):
            raise TypeError(f"Expected string from apply_chat_template(tokenize=False), got {type(rendered).__name__}")
        return rendered

    @staticmethod
    def _extract_token_ids(encoded) -> list[int]:
        if hasattr(encoded, "input_ids"):
            return list(encoded.input_ids)
        if isinstance(encoded, Mapping) and "input_ids" in encoded:
            return list(encoded["input_ids"])
        return list(encoded)

    def _apply_chat_template_ids(self, messages: Sequence[Mapping[str, str]]) -> list[int]:
        if not self.supports_exact_rendered_count:
            raise ValueError(
                f"HFTokenizer({self.model_path!r}) has no chat_template (supports_exact_rendered_count=False); "
                "cannot perform exact role-framed rendered token counting."
            )
        try:
            encoded = self.tokenizer.apply_chat_template(
                list(messages),
                tokenize=True,
                add_generation_prompt=True,
            )
        except ImportError as exc:
            raise RuntimeError(
                "HFTokenizer has a chat_template; install jinja2 to count rendered chat tokens."
            ) from exc
        return self._extract_token_ids(encoded)

    def count_rendered_tokens(self, messages: Sequence[Mapping[str, str]]) -> int:
        """Return rendered token count via the tokenizer's chat_template; fails loudly if unavailable."""
        return len(self._apply_chat_template_ids(messages))

    def count_rendered_tokens_and_evidence_depths(
        self,
        messages: Sequence[Mapping[str, str]],
        evidence_blocks: Sequence[str],
    ) -> tuple[int, list[float] | None]:
        """Count rendered tokens and map evidence spans to rendered token depths via offset_mapping.

        On fast HF tokenizers, asserts exact token-ID parity between
        ``apply_chat_template(..., tokenize=True)`` and ``return_offsets_mapping=True``
        re-tokenization of the rendered text (raising ``ValueError`` loudly on mismatch).
        Returns ``(rendered_tokens, None)`` when ``offset_mapping`` is unavailable.
        """
        rendered_text = self.render_chat_text(messages)
        direct_ids = self._apply_chat_template_ids(messages)
        if not getattr(self.tokenizer, "is_fast", False):
            return len(direct_ids), None

        try:
            enc = self.tokenizer(rendered_text, add_special_tokens=False, return_offsets_mapping=True)
        except (NotImplementedError, TypeError, ValueError):
            return len(direct_ids), None

        offsets = enc.get("offset_mapping") if isinstance(enc, Mapping) else getattr(enc, "offset_mapping", None)
        input_ids = enc.get("input_ids") if isinstance(enc, Mapping) else getattr(enc, "input_ids", None)
        if offsets is None or input_ids is None:
            return len(direct_ids), None

        re_ids = list(input_ids)
        if len(re_ids) != len(direct_ids) or re_ids != direct_ids:
            raise ValueError(
                "Rendered-token parity mismatch between apply_chat_template(tokenize=True) "
                f"(len={len(direct_ids)}) and return_offsets_mapping=True re-tokenization "
                f"(len={len(re_ids)}) for HFTokenizer({self.model_path!r})."
            )

        total_tokens = len(direct_ids)
        ends = [int(end) for _, end in offsets]
        depths: list[float] = []
        for blk in evidence_blocks:
            char_start = rendered_text.find(blk)
            if char_start < 0:
                raise ValueError("Evidence block not found in rendered chat prompt during offset mapping")
            tok_idx = bisect_right(ends, char_start)
            depths.append(round(min(1.0, tok_idx / max(1, total_tokens)), 4))
        return total_tokens, depths

    def fingerprint(self) -> dict[str, str]:
        """Return deterministic tokenizer metadata and local config SHA-256 when available."""
        fp: dict[str, str] = {
            "tokenizer_type": "hf",
            "tokenizer_path": self.model_path,
            "tokenizer_class": type(self.tokenizer).__name__,
        }
        base = Path(self.model_path)
        if base.is_dir():
            h = hashlib.sha256()
            hashed_files = []
            for fname in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
                fpath = base / fname
                if fpath.is_file():
                    h.update(fname.encode("utf-8"))
                    h.update(fpath.read_bytes())
                    hashed_files.append(fname)
            if hashed_files:
                fp["config_files"] = ",".join(hashed_files)
                fp["config_sha256"] = h.hexdigest()
        return fp


class OpenAITokenizer:
    """
    Tokenizer from tiktoken
    """

    supports_exact_token_count: bool = True
    # tiktoken encodes plain text only and does not render provider chat role framing.
    supports_exact_rendered_count: bool = False

    def __init__(self, model_path="cl100k_base") -> None:
        import tiktoken

        self.model_path = str(model_path)
        self.tokenizer = tiktoken.get_encoding(model_path)

    def text_to_tokens(self, text: str) -> List[int]:
        tokens = self.tokenizer.encode(text)
        return tokens

    def tokens_to_text(self, tokens: List[int]) -> str:
        text = self.tokenizer.decode(tokens)
        return text

    def count_tokens(self, text: str) -> int:
        return len(self.tokenizer.encode(text))

    def count_rendered_tokens(self, messages: Sequence[Mapping[str, str]]) -> int:
        raise ValueError(
            "OpenAITokenizer (tiktoken) does not apply role-framed chat rendering "
            "(supports_exact_rendered_count=False). Use an HFTokenizer with a chat_template "
            "for exact rendered token counting."
        )

    def fingerprint(self) -> dict[str, str]:
        return {
            "tokenizer_type": "openai",
            "tokenizer_path": self.model_path,
            "tokenizer_class": type(self.tokenizer).__name__,
        }


class GeminiTokenizer:
    """
    Tokenizer from gemini
    """

    # Remote count API has no local exact token-counting or role-framed rendering contract.
    supports_exact_token_count: bool = False
    supports_exact_rendered_count: bool = False

    def __init__(self, model_path="gemini-1.5-pro-latest") -> None:
        import google.generativeai as genai

        self.model_path = str(model_path)
        genai.configure(api_key=os.environ["GEMINI_API_KEY"])
        self.model = genai.GenerativeModel(model_path)

    @retry(wait=wait_fixed(60) + wait_random(0, 10), stop=stop_after_attempt(3))
    def text_to_tokens(self, text: str) -> List[int]:
        tokens = list(range(self.model.count_tokens(text).total_tokens))
        return tokens

    def tokens_to_text(self, tokens: List[int]) -> str:
        pass

    def count_tokens(self, text: str) -> int:
        return int(self.model.count_tokens(text).total_tokens)

    def count_rendered_tokens(self, messages: Sequence[Mapping[str, str]]) -> int:
        raise ValueError(
            "GeminiTokenizer does not support local exact rendered token counting "
            "(supports_exact_rendered_count=False)."
        )

    def fingerprint(self) -> dict[str, str]:
        return {
            "tokenizer_type": "gemini",
            "tokenizer_path": self.model_path,
            "tokenizer_class": "GeminiTokenizer",
        }
