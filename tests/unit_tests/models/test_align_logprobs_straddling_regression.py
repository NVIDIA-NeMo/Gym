"""Regression test for _align_logprobs_to_text when a BPE token straddles a stripped tag boundary."""

from nemo_gym.models.chat_completions_converter import _align_logprobs_to_text


def test_align_logprobs_to_text_returns_none_when_token_straddles_removed_span():
    """Tokens partially overlapping a removed reasoning span must cause logprobs to be dropped (return None)."""
    straddling = [
        {"token": "<think>abc", "logprob": -0.1},
        {"token": "</think>\n", "logprob": -0.2},
        {"token": "42", "logprob": -0.3},
    ]
    assert _align_logprobs_to_text(straddling, original="<think>abc</think>\n42", removed=[(0, 18)]) is None

    clean = [
        {"token": "<think>abc", "logprob": -0.1},
        {"token": "</think>", "logprob": -0.2},
        {"token": "\n", "logprob": -0.3},
        {"token": "42", "logprob": -0.4},
    ]
    kept = _align_logprobs_to_text(clean, original="<think>abc</think>\n42", removed=[(0, 18)])
    assert kept is not None
    assert [e["token"] for e in kept] == ["\n", "42"]
