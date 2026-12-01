"""Fixed Pi judging text and its identity, separate from operational runner code."""

import hashlib
import json
from pathlib import Path
from string import Template


PROMPTS = json.loads(Path(__file__).with_name("turn-prompts.json").read_text())


def protocol_hash(instruction: str, evidence_checks: bool = True, *, templates: dict | None = None) -> str:
    payload = {
        "instruction": instruction,
        "turn_prompts": PROMPTS if templates is None else templates,
        "evidence_checks": evidence_checks,
    }
    encoded = json.dumps(payload, sort_keys=True).encode()
    return "sha256:" + hashlib.sha256(encoded).hexdigest()


def item_prompt(
    config: dict,
    item: dict,
    index: int,
    total: int,
    files: list[str],
    *,
    templates: dict | None = None,
) -> str:
    templates = PROMPTS if templates is None else templates
    prompt = Template(templates["item"]).substitute(
        instruction=config["instruction"],
        captured_files=json.dumps(files, ensure_ascii=False),
        position=index + 1,
        total=total,
        item_json=json.dumps(item, ensure_ascii=False, indent=2),
        item_id=item["id"],
    )
    if config.get("evidence_checks"):
        prompt += templates["evidence_append"]
    return prompt


def correction_prompt(config: dict, item_id: str, error: str, *, templates: dict | None = None) -> str:
    templates = PROMPTS if templates is None else templates
    name = "evidence_correction" if config.get("evidence_checks") else "correction"
    return Template(templates[name]).substitute(item_id=item_id, error=error)


def verification_template(config: dict, *, templates: dict | None = None) -> str | None:
    """Explicit experimental option; absent means the unchanged one-turn protocol."""
    templates = PROMPTS if templates is None else templates
    option = templates.get("experimental_verification")
    if option is None:
        return None
    if (
        not isinstance(option, dict)
        or set(option) not in ({"enabled", "prompt"}, {"enabled", "prompt", "timing"})
        or type(option["enabled"]) is not bool
        or not isinstance(option["prompt"], str)
    ):
        raise ValueError("Malformed experimental_verification option")
    if option.get("timing", "after-each-item") not in ("after-each-item", "after-all-items"):
        raise ValueError("Unknown experimental verification timing")
    if not option["enabled"]:
        return None
    if not option["prompt"].strip() or not config.get("evidence_checks"):
        raise ValueError("Experimental verification needs a prompt and evidence checks")
    if config.get("mode", "pi") != "pi":
        raise ValueError("Experimental verification requires ordinary Pi mode")
    return option["prompt"]


def verification_timing(config: dict, *, templates: dict | None = None) -> str | None:
    """Timing is part of the prompt contract; old explicit pilots keep their order."""
    templates = PROMPTS if templates is None else templates
    if verification_template(config, templates=templates) is None:
        return None
    return templates["experimental_verification"].get("timing", "after-each-item")


def verification_prompt(config: dict, item: dict, index: int, total: int, files: list[str], initial: dict) -> str:
    template = verification_template(config)
    if template is None:
        raise ValueError("Experimental verification is not enabled")
    return (
        item_prompt(config, item, index, total, files)
        + "\n\n"
        + template
        + "\nInitial validated judgment and checklist (not an expected answer):\n"
        + json.dumps(initial, ensure_ascii=False, indent=2)
    )
