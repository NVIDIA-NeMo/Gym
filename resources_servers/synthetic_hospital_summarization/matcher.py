# SPDX-FileCopyrightText: Copyright (c) 2026 sparkcpark
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT

# Original Synthetic Hospital portions remain under MIT; NVIDIA modifications follow.
# SPDX-FileCopyrightText: Modifications Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Synthetic Hospital source (MIT): https://github.com/sparkcpark/synthetic_hospital/blob/
# 911f34c4ac65a508543c4b3b90c373a0cd16534d/eval/semantic_match.py
# Changes: this header and formatting; the pairwise similarity functions, which this benchmark does not use, are
# left out. The behavior of phrase_in_text and count_present is preserved; tests/test_matcher.py holds outputs of
# the original for comparison.
"""Deterministic, abbreviation-aware clinical string matching.

The recall-oriented entry point of the source's matcher: is a finding mentioned in a free-text summary? A finding
counts as mentioned when its abbreviation-expanded name is a substring of the expanded text, or when at least 70% of
its content tokens occur in the text.

No external dependencies; pure-Python and deterministic.
"""

from __future__ import annotations

import re
from functools import lru_cache


# Token-coverage threshold for phrase_in_text recall matching.
_PHRASE_COVERAGE = 0.70

# Clinical stopwords (generic connective/structural tokens that should not
# carry matching weight).
_STOPWORDS = frozenset(
    {
        "of",
        "the",
        "a",
        "an",
        "and",
        "or",
        "with",
        "without",
        "due",
        "to",
        "in",
        "on",
        "for",
        "by",
        "at",
        "as",
        "is",
        "was",
        "are",
        "patient",
        "history",
        "status",
        "post",
        "type",
        "unspecified",
        "other",
        "nos",
        "disease",
        "disorder",
        "syndrome",
        "chronic",
        "acute",
        "left",
        "right",
        "bilateral",
    }
)

# ~90 common clinical shorthand expansions (Appendix-A: "80 common clinical
# shorthand expansions"). Expanded one extra notch for coverage.
# The table is the source's, entry for entry, so that a finding matches here exactly when it matches there. That
# includes a repeated key ("ckd", the same expansion both times) and a key no token can equal ("af " with a space).
_ABBREV_MAP: dict[str, str] = {
    "t1dm": "type 1 diabetes mellitus",
    "t2dm": "type 2 diabetes mellitus",
    "dm": "diabetes mellitus",
    "dm2": "type 2 diabetes mellitus",
    "htn": "hypertension",
    "ckd": "chronic kidney disease",
    "esrd": "end stage renal disease",
    "aki": "acute kidney injury",
    "cad": "coronary artery disease",
    "chf": "congestive heart failure",
    "hfref": "heart failure with reduced ejection fraction",
    "hfpef": "heart failure with preserved ejection fraction",
    "chb": "complete heart block",
    "mi": "myocardial infarction",
    "stemi": "st elevation myocardial infarction",
    "nstemi": "non st elevation myocardial infarction",
    "afib": "atrial fibrillation",
    "af": "atrial fibrillation",
    "aflutter": "atrial flutter",
    "svt": "supraventricular tachycardia",
    "vt": "ventricular tachycardia",
    "vf": "ventricular fibrillation",
    "pe": "pulmonary embolism",
    "dvt": "deep vein thrombosis",
    "vte": "venous thromboembolism",
    "copd": "chronic obstructive pulmonary disease",
    "ild": "interstitial lung disease",
    "osa": "obstructive sleep apnea",
    "ards": "acute respiratory distress syndrome",
    "uri": "upper respiratory infection",
    "uti": "urinary tract infection",
    "cap": "community acquired pneumonia",
    "hap": "hospital acquired pneumonia",
    "gerd": "gastroesophageal reflux disease",
    "ibd": "inflammatory bowel disease",
    "ibs": "irritable bowel syndrome",
    "uc": "ulcerative colitis",
    "gib": "gastrointestinal bleed",
    "ugib": "upper gastrointestinal bleed",
    "lgib": "lower gastrointestinal bleed",
    "cirrhosis": "cirrhosis",
    "nash": "nonalcoholic steatohepatitis",
    "nafld": "nonalcoholic fatty liver disease",
    "cva": "cerebrovascular accident",
    "tia": "transient ischemic attack",
    "sah": "subarachnoid hemorrhage",
    "ich": "intracerebral hemorrhage",
    "ms": "multiple sclerosis",
    "sz": "seizure",
    "ra": "rheumatoid arthritis",
    "sle": "systemic lupus erythematosus",
    "oa": "osteoarthritis",
    "gout": "gout",
    "hld": "hyperlipidemia",
    "dlp": "dyslipidemia",
    "hypothyroid": "hypothyroidism",
    "dka": "diabetic ketoacidosis",
    "hhs": "hyperosmolar hyperglycemic state",
    "dki": "diabetic ketoacidosis",
    "ods": "osmotic demyelination syndrome",
    "af ": "atrial fibrillation",
    "bph": "benign prostatic hyperplasia",
    "aaa": "abdominal aortic aneurysm",
    "pad": "peripheral artery disease",
    "pvd": "peripheral vascular disease",
    "anemia": "anemia",
    "ida": "iron deficiency anemia",
    "ckd": "chronic kidney disease",
    "sob": "shortness of breath",
    "doe": "dyspnea on exertion",
    "cp": "chest pain",
    "abd": "abdominal",
    "n/v": "nausea and vomiting",
    "loc": "loss of consciousness",
    "ams": "altered mental status",
    "fx": "fracture",
    "ca": "cancer",
    "mets": "metastases",
    "ln": "lymph node",
    "wbc": "white blood cell count",
    "hgb": "hemoglobin",
    "hct": "hematocrit",
    "plt": "platelet count",
    "cr": "creatinine",
    "bun": "blood urea nitrogen",
    "na": "sodium",
    "k": "potassium",
    "hco3": "bicarbonate",
    "ldl": "low density lipoprotein",
    "hdl": "high density lipoprotein",
    "tg": "triglycerides",
    "a1c": "hemoglobin a1c",
    "hba1c": "hemoglobin a1c",
    "bnp": "b type natriuretic peptide",
    "trop": "troponin",
    "lfts": "liver function tests",
    "tsh": "thyroid stimulating hormone",
    "egfr": "estimated glomerular filtration rate",
    "gfr": "glomerular filtration rate",
    "bp": "blood pressure",
    "hr": "heart rate",
    "rr": "respiratory rate",
    "ef": "ejection fraction",
}

_WORD_RE = re.compile(r"[a-z0-9]+")


def _expand_abbreviations(text: str) -> str:
    """Lowercase and expand known abbreviations token-by-token."""
    text = text.lower()
    # Handle a few slash/punctuation forms before tokenizing.
    text = text.replace("n/v", " nausea and vomiting ")
    tokens = _WORD_RE.findall(text)
    out: list[str] = []
    for tok in tokens:
        out.append(_ABBREV_MAP.get(tok, tok))
    return " ".join(out)


@lru_cache(maxsize=8192)
def _content_tokens(text: str) -> frozenset[str]:
    """Abbreviation-expanded, stop-filtered content tokens."""
    expanded = _expand_abbreviations(text)
    toks = {t for t in _WORD_RE.findall(expanded) if t not in _STOPWORDS}
    return frozenset(toks)


@lru_cache(maxsize=8192)
def _normalized_phrase(text: str) -> str:
    """Abbreviation-expanded, whitespace-normalized phrase (keeps order)."""
    return " ".join(_expand_abbreviations(text).split())


def phrase_in_text(phrase: str, text: str, coverage: float = _PHRASE_COVERAGE) -> bool:
    """Recall match: is `phrase` (a finding name) mentioned in free-text `text`?

    Hit if (a) the abbreviation-expanded phrase is a substring of the expanded
    text, or (b) at least `coverage` of the phrase's content tokens appear in
    the text's content-token set (catches abbreviation/synonym/word-order
    variation, e.g. "T2DM" vs "type 2 diabetes").
    """
    if not phrase or not text:
        return False
    np_phrase = _normalized_phrase(phrase)
    np_text = _normalized_phrase(text)
    if np_phrase and np_phrase in np_text:
        return True
    p_tokens = _content_tokens(phrase)
    if not p_tokens:
        return np_phrase in np_text
    t_tokens = _content_tokens(text)
    covered = len(p_tokens & t_tokens) / len(p_tokens)
    return covered >= coverage


def count_present(phrases: list[str], text: str, coverage: float = _PHRASE_COVERAGE) -> int:
    """How many of `phrases` are mentioned in `text` (recall numerator)."""
    return sum(1 for p in phrases if phrase_in_text(p, text, coverage))
