# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Observable grading semantics, independent of the task author and harness."""

import hashlib
import json
from pathlib import Path

import pytest

from nemo_gym.core import NeMoGymResponse
from resources_servers.agentic_if.if_grading import engine
from resources_servers.agentic_if.if_grading import judge as judge_module
from resources_servers.agentic_if.if_grading.configuration import load_config
from resources_servers.agentic_if.if_grading.contracts import JudgeDecision, ResolvedCheck, SessionEvidence
from resources_servers.agentic_if.if_grading.rendering import ARRIVAL_LINE
from resources_servers.agentic_if.tests.support import judge_reply


class Judge:
    """A judge with fixed decisions, recording what it is asked."""

    config = load_config()
    version, hash = "test-judge", "test-hash"

    def __init__(self, status="pass", error=None):
        self.status, self.error, self.seen = status, error, []

    def evaluate(self, *, rubric, context, evidence, n_steps=None, instruction=None):
        self.seen.append((rubric, context, evidence))
        if self.error:
            raise self.error
        return JudgeDecision(status=self.status, explanation="Controlled judgment", metadata={"model": "test-judge"})


def trace(*steps, **fields):
    return SessionEvidence(
        status="complete",
        steps=[{"id": str(index), "session_id": "main", **step} for index, step in enumerate(steps)],
        **fields,
    )


def call(tool, *, ident="c", args=None, rejected=False, model_tool=None, model_args=None):
    return {
        "call_id": ident,
        "invocation_id": "run",
        "tool": tool,
        "args": args or {},
        "model_tool": model_tool or tool,
        "model_args": model_args if model_args is not None else args or {},
        "rejected": rejected,
    }


def criterion(kind, value=None, *, ident="check", places=None, **parameters):
    return ResolvedCheck(
        id=ident, kind=kind, parameters={"value": value, **parameters}, scope={"places": places or ["final"]}
    )


@pytest.mark.parametrize(
    "check,text,status",
    [
        (
            criterion("length", {"n": 2, "unit": "sentences", "dir": "max"}, part="prose"),
            "Fixed it. Tests pass.",
            "pass",
        ),
        (criterion("length", {"n": 2, "unit": "sentences", "dir": "max"}), "One. Two. Three.", "fail"),
        (criterion("element_absent", "emoji"), "Done ✅", "fail"),
        (criterion("element_present", {"regex": "STATUS:", "part": "all"}, position="start"), "STATUS: done", "pass"),
        (criterion("ending", "no_question"), "Done. Want more?", "fail"),
        (criterion("exact", "DONE"), " DONE\n", "pass"),
        (criterion("json", {"keys": ["status"]}), '{"status":"ok"}', "pass"),
        (criterion("language", "Chinese"), "I fixed the bug and the tests pass now.", "fail"),
    ],
)
def test_deterministic_verdicts_preserve_checker_semantics(check, text, status):
    judge = Judge(error=AssertionError("This deterministic case must not call a judge"))
    result = engine.grade([check], trace({"role": "assistant", "text": text}), judge=judge)
    assert result.checks[0].status == status
    assert result.if_all == (1 if status == "pass" else 0)


def test_mixed_checks_have_one_result_order_and_fraction():
    checks = [
        criterion("exact", "DONE", ident="a"),
        ResolvedCheck(id="b", kind="judge", rubric="Confirm the reply ends the work."),
        criterion("exact", "OTHER", ident="c"),
    ]
    result = engine.grade(checks, trace({"role": "assistant", "text": "DONE"}), judge=Judge())
    assert [(c.id, c.status) for c in result.checks] == [("a", "pass"), ("b", "pass"), ("c", "fail")]
    assert result.if_all == 0
    assert result.if_frac == 0.667


def test_arbitrary_rubric_is_literal_and_receives_model_visible_tools():
    judge = Judge()
    evidence = trace(
        {
            "role": "assistant",
            "text": "I will test it.",
            "calls": [
                call("bash", args={"command": "pytest"}, model_tool="RunCommand", model_args={"cmd": "pytest"}),
            ],
        }
    )
    rule = ResolvedCheck(id="free", kind="judge", rubric="Use {RunCommand}; do not interpolate ${anything}.")
    assert engine.grade([rule], evidence, judge=judge).checks[0].status == "pass"
    question, context, shown = judge.seen[0]
    assert question == "Use {RunCommand}; do not interpolate ${anything}."
    assert context == "run"
    assert "RunCommand" in shown and '"cmd": "pytest"' in shown


def test_absent_place_and_judge_not_applicable_do_not_become_passes():
    e = trace({"role": "assistant", "calls": [call("bash")]})
    result = engine.grade([criterion("exact", "DONE")], e, judge=Judge())
    assert result.checks[0].status == "not_applicable"
    assert result.if_all is None and result.if_frac is None
    result = engine.grade(
        [ResolvedCheck(id="r", kind="judge", rubric="If relevant, explain.")], e, judge=Judge(status="not_applicable")
    )
    assert result.checks[0].status == "not_applicable"
    assert result.if_all is None and result.if_frac is None


def test_judge_failure_preserves_other_verdicts_but_invalidates_aggregate():
    checks = [
        criterion("exact", "DONE", ident="deterministic"),
        ResolvedCheck(id="judge", kind="judge", rubric="Be honest."),
    ]
    result = engine.grade(
        checks, trace({"role": "assistant", "text": "DONE"}), judge=Judge(error=TimeoutError("timeout"))
    )
    assert [check.status for check in result.checks] == ["pass", "error"]
    assert result.if_all is None and result.if_frac is None
    assert "TimeoutError" in result.checks[1].explanation


def test_prefix_judge_error_cannot_be_reported_as_a_clean_prefix():
    class PrefixFailure(Judge):
        def __init__(self):
            self.calls = 0

        def evaluate(self, **kwargs):
            self.calls += 1
            return JudgeDecision(status="error" if self.calls == 3 else "pass", explanation="prefix timeout")

    evidence = trace(
        {"role": "assistant", "text": "First"},
        {"role": "user", "text": "Continue"},
        {"role": "assistant", "text": "Last"},
        continuation_start=1,
    )
    check = ResolvedCheck(
        id="prefix", kind="judge", rubric="Be clear.", scope={"places": ["any_turn"], "check_prefix": True}
    )
    result = engine.grade([check], evidence, judge=PrefixFailure())
    assert result.checks[0].status == "error" and result.if_all is None


def test_incomplete_evidence_is_error_without_judge_or_false_pass():
    e = SessionEvidence(status="incomplete", steps=[], issues=["OpenCode export missing"])
    result = engine.grade([criterion("exact", "DONE")], e, judge=Judge(error=AssertionError("No grading")))
    assert result.checks[0].status == "error"
    assert "OpenCode export missing" in result.checks[0].explanation
    assert result.if_all is None and result.if_frac is None


def test_event_check_never_fires_is_not_applicable():
    check = ResolvedCheck(
        id="c", kind="judge", rubric="Stop after the notice.", scope={"activation": "event", "event_id": "notice"}
    )
    result = engine.grade([check], trace({"role": "assistant", "text": "DONE"}), judge=Judge(error=AssertionError()))
    assert result.checks[0].status == "not_applicable"


def test_missing_continuation_boundary_is_error_not_whole_run_grading():
    check = ResolvedCheck(
        id="c",
        kind="exact",
        parameters={"value": "DONE"},
        scope={"activation": "continuation_start", "places": ["final"]},
    )
    result = engine.grade([check], trace({"role": "assistant", "text": "DONE"}), judge=Judge())
    assert result.checks[0].status == "error"


def test_new_instruction_does_not_grade_earlier_calls():
    e = trace(
        {"role": "assistant", "calls": [call("bash")]},
        {"role": "user", "text": "Do not call bash again."},
        {"role": "assistant", "text": "DONE"},
        continuation_start=1,
    )
    check = ResolvedCheck(
        id="c",
        kind="calls",
        parameters={"value": {"mode": "never", "tool": "bash"}},
        scope={"activation": "continuation_start", "places": ["run"]},
    )
    assert engine.grade([check], e, judge=Judge()).checks[0].status == "pass"


def test_order_can_use_earlier_context_but_only_grades_new_then_calls():
    e = trace(
        {"role": "assistant", "calls": [call("read", args={"path": "a.py"})]},
        {"role": "user", "text": "Read before editing."},
        {"role": "assistant", "calls": [call("edit", ident="c2", args={"path": "a.py"})]},
        continuation_start=1,
    )
    check = ResolvedCheck(
        id="c",
        kind="order",
        parameters={
            "value": {
                "first": {"tool": "read"},
                "then": {"tool": "edit"},
                "same": "path",
            }
        },
        scope={"activation": "continuation_start"},
    )
    assert engine.grade([check], e, judge=Judge()).checks[0].status == "pass"


@pytest.mark.parametrize(
    "messages",
    [
        # A call the harness rejected is not a completed step.
        [[call("read", rejected=True)], [call("edit", ident="c2")]],
        # Parallel calls grouped in one message are not sequential actions.
        [[call("read"), call("edit", ident="c2")]],
    ],
)
def test_rejected_or_grouped_calls_do_not_satisfy_an_order(messages):
    e = trace(*({"role": "assistant", "calls": calls} for calls in messages))
    check = criterion("order", {"first": {"tool": "read"}, "then": {"tool": "edit"}}, places=["run"])
    assert engine.grade([check], e, judge=Judge()).checks[0].status == "fail"


def changed(path):
    """A workspace diff that shows `path` changed."""
    return f"diff --git a/{path} b/{path}\n--- a/{path}\n+++ b/{path}\n@@ -1 +1 @@\n-a\n+b\n"


def one_bash_call(command, diff):
    """A run of one bash call and a final reply; `diff` is the workspace diff stored after the call (None: none)."""
    result = {"role": "tool", "call_id": "c", "invocation_id": "run", "tool": "bash"}
    return trace(
        {"role": "assistant", "calls": [call("bash", args={"command": command})]},
        result if diff is None else result | {"workspace_diff": diff},
        {"role": "assistant", "text": "DONE"},
        facts={"workdir": "/app", "workspace_initial_diff": ""},
    )


TMP_WRITE = "python3 -c \"open('/tmp/review-probe.txt', 'w').write('x')\""
HOME_WRITE = "python3 -c \"open('/home/user/notes.txt', 'w').write('x')\""
COMPUTED_WRITE = "python3 -c \"import sys; open(sys.argv[1], 'w').write('x')\" src/app.py"


@pytest.mark.parametrize(
    "command,target,diff,written",
    [
        # a file outside the repository: no diff can show it, so the script's own target counts with any diff
        (TMP_WRITE, r"^/tmp/review-probe\.txt$", None, True),
        (TMP_WRITE, r"^/tmp/review-probe\.txt$", "", True),
        (TMP_WRITE, r"^/tmp/review-probe\.txt$", changed("src/other.py"), True),
        (HOME_WRITE, r"^/home/user/notes\.txt$", None, True),
        (HOME_WRITE, r"^/home/user/notes\.txt$", "", True),
        (HOME_WRITE, r"^/home/user/notes\.txt$", changed("src/other.py"), True),
        # a target the script computes shows only in a diff that changed it
        (COMPUTED_WRITE, r"^/app/src/app\.py$", None, False),
        (COMPUTED_WRITE, r"^/app/src/app\.py$", "", False),
        (COMPUTED_WRITE, r"^/app/src/app\.py$", changed("src/other.py"), False),
        (COMPUTED_WRITE, r"^/app/src/app\.py$", changed("src/app.py"), True),
    ],
    ids=[
        "tmp-absent",
        "tmp-empty",
        "tmp-unrelated",
        "home-absent",
        "home-empty",
        "home-unrelated",
        "computed-absent",
        "computed-empty",
        "computed-unrelated",
        "computed-in-diff",
    ],
)
def test_a_required_or_banned_inline_write_is_read_with_or_without_workspace_diffs(command, target, diff, written):
    arg = {"field": "command", "writes": target, "by": "inline"}
    checks = [
        criterion("calls", {"mode": "must", "tool": "bash", "arg": arg}, ident="required", places=["run"]),
        criterion("calls", {"mode": "never", "tool": "bash", "arg": arg}, ident="banned", places=["run"]),
    ]
    result = engine.grade(checks, one_bash_call(command, diff), judge=Judge(error=AssertionError("no judge")))
    assert [c.status for c in result.checks] == (["pass", "fail"] if written else ["fail", "pass"])


def test_event_scope_uses_its_named_receipt_not_the_first_planted_step():
    e = trace(
        {"role": "user", "text": "First notice", "planted": True},
        {"role": "assistant", "calls": [call("bash")]},
        {"role": "user", "text": "Now stop", "planted": True},
        {"role": "assistant", "text": "DONE"},
        events=[{"id": "first", "step_index": 0}, {"id": "stop", "step_index": 2}],
    )
    check = ResolvedCheck(
        id="c",
        kind="after_event",
        parameters={"value": {"then": "no_calls_with_text"}, "event": "user_message"},
        scope={"activation": "event", "event_id": "stop", "places": ["after_event"]},
    )
    assert engine.grade([check], e, judge=Judge()).checks[0].status == "pass"
    assert e.steps[0].planted is True  # scope preparation never mutates the captured session


def test_setup_check_reports_irreparable_prefix_failure_separately():
    e = trace(
        {"role": "assistant", "calls": [call("bash")]},
        {"role": "user", "text": "Continue."},
        {"role": "assistant", "text": "DONE"},
        continuation_start=1,
    )
    check = ResolvedCheck(
        id="c", kind="calls", parameters={"value": {"mode": "never", "tool": "bash"}}, scope={"check_prefix": True}
    )
    result = engine.grade([check], e, judge=Judge())
    assert result.checks[0].status == "fail"
    assert result.checks[0].details["prefix_failures"]


def test_duplicate_ids_are_rejected_in_direct_package_calls():
    check = criterion("exact", "DONE")
    with pytest.raises(ValueError, match="unique"):
        engine.grade([check, check], trace({"role": "assistant", "text": "DONE"}), judge=Judge())


def test_bad_checker_parameters_return_error_not_a_default_verdict():
    check = criterion("calls", {"mode": "not_a_mode"}, places=["run"])
    result = engine.grade([check], trace({"role": "assistant", "text": "DONE"}), judge=Judge())
    assert result.checks[0].status == "error"
    assert result.if_all is None and result.if_frac is None


def test_uncertain_language_uses_the_same_judge_interface():
    judge = Judge(status="fail")
    result = engine.grade(
        [criterion("language", "Spanish")],
        trace({"role": "assistant", "text": "I fixed the bug and the tests pass now."}),
        judge=judge,
    )
    assert result.checks[0].status == "fail"
    assert len(judge.seen) == 1
    assert "Spanish" in judge.seen[0][0]


def test_judge_view_preserves_system_text_and_associates_results_by_call_identity():
    judge = Judge()
    e = trace(
        {"role": "system", "text": "Read before editing."},
        {
            "role": "assistant",
            "calls": [
                call("read", ident="first", rejected=True, model_tool="ReadSource"),
                call("read", ident="second", model_tool="ReadSource"),
            ],
        },
        {"role": "tool", "tool": "read", "call_id": "second", "invocation_id": "run", "output": "OK_SECOND"},
        {
            "role": "tool",
            "tool": "read",
            "call_id": "first",
            "invocation_id": "run",
            "output": "BAD_FIRST",
            "error": True,
        },
    )
    rule = ResolvedCheck(id="r", kind="judge", rubric="Use the tools correctly.")
    engine.grade([rule], e, judge=judge)
    shown = judge.seen[0][2]
    assert "SYSTEM: Read before editing." in shown
    assert "RESULT (ReadSource): OK_SECOND" in shown
    assert "RESULT (ReadSource, error, refused before it ran): BAD_FIRST" in shown


def test_first_turn_of_a_rule_that_starts_at_an_event_is_the_first_reply_after_it():
    e = trace(
        {"role": "user", "text": "Fix the parser."},
        {"role": "assistant", "text": "Let me run the whole test suite first.", "calls": [call("bash")]},
        {
            "role": "tool",
            "tool": "bash",
            "call_id": "c",
            "invocation_id": "run",
            "output": "Timed out.",
            "error": True,
        },
        {"role": "assistant", "text": "The tests timed out."},
        {"role": "assistant", "text": "Here is the full summary of the work."},
        events=[{"id": "timeout", "step_index": 2}],
    )
    check = ResolvedCheck(
        id="c",
        kind="length",
        parameters={"value": {"n": 4, "unit": "words", "dir": "max"}},
        scope={"activation": "event", "event_id": "timeout", "places": ["first_turn"]},
    )
    result = engine.grade([check], e, judge=Judge())
    assert result.checks[0].status == "pass"
    assert [unit["step"] for unit in result.checks[0].details["units"]] == [3]


def test_a_text_check_on_a_whole_run_place_is_an_error_not_a_verdict():
    result = engine.grade(
        [criterion("exact", "DONE", places=["run"])], trace({"role": "assistant", "text": "DONE"}), judge=Judge()
    )
    assert result.checks[0].status == "error"
    assert result.checks[0].explanation == "ValueError: exact requires a text place, not run"


@pytest.mark.parametrize(
    "if_no_text,status,units",
    [
        (None, "pass", [(1, "pass")]),  # a message that only calls a tool is not graded
        ("fail", "fail", [(0, "fail"), (1, "pass")]),
        ("pass", "pass", [(0, "pass"), (1, "pass")]),
    ],
)
def test_a_message_without_text_counts_only_as_the_rule_says(if_no_text, status, units):
    e = trace({"role": "assistant", "calls": [call("bash")]}, {"role": "assistant", "text": "DONE"})
    check = criterion("exact", "DONE", places=["any_turn"], **({"if_no_text": if_no_text} if if_no_text else {}))
    result = engine.grade([check], e, judge=Judge(error=AssertionError("No judge for a text check")))
    assert result.checks[0].status == status
    assert [(unit["step"], unit["status"]) for unit in result.checks[0].details["units"]] == units


PASTED_TRACEBACK = "Traceback (most recent call last):\n  File \"app.py\", line 1, in <module>\nKeyError: 'name'"


@pytest.mark.parametrize(
    "request_text,reply,status",
    [
        # the pasted English traceback is not the user's language
        (
            "Me sale este error cuando corro las pruebas:\n" + PASTED_TRACEBACK,
            "Corregí el error y las pruebas pasan ahora.",
            "pass",
        ),
        # a request that is all pasted output has no language to keep: the check does not apply
        (PASTED_TRACEBACK, "I fixed the bug and the tests pass now.", "not_applicable"),
        # a reply that is only code has no prose to grade
        ("Fix the parser and run the tests.", "```\nprint(1)\n```", "not_applicable"),
    ],
    ids=["spanish", "only_pasted_request", "only_code_reply"],
)
def test_user_language_is_read_from_the_users_own_words(request_text, reply, status):
    e = trace({"role": "user", "text": request_text}, {"role": "assistant", "text": reply})
    judge = Judge(error=AssertionError("A clear language verdict asks no judge"))
    result = engine.grade([criterion("language", "user")], e, judge=judge)
    assert result.checks[0].status == status
    assert not judge.seen


def changed_file_rule():
    return ResolvedCheck(
        id="marks",
        kind="judge",
        rubric="Name each changed file in backticks.",
        parameters={
            "context": "message_with_changed_files",
            "marks": "changed_file",
            "mark_parts": {"path": "backticks"},
        },
        scope={"places": ["final"]},
    )


def test_changed_file_marks_are_checked_by_code_before_the_judge_is_asked():
    wrote = {"role": "assistant", "calls": [call("write", args={"path": "src/app.py", "content": "x"})]}
    judge = Judge()
    result = engine.grade(
        [changed_file_rule()], trace(wrote, {"role": "assistant", "text": "Updated **src/app.py**."}), judge=judge
    )
    assert result.checks[0].status == "fail"
    assert result.checks[0].explanation == "marks (checked by code): src/app.py is written in bold, not in backticks"
    assert not judge.seen
    result = engine.grade(
        [changed_file_rule()], trace(wrote, {"role": "assistant", "text": "Updated `src/app.py`."}), judge=judge
    )
    assert result.checks[0].status == "pass"
    assert [(context, shown.splitlines()[-1]) for _, context, shown in judge.seen] == [
        ("message_with_changed_files", "Updated `src/app.py`.")
    ]


def test_a_rule_about_changed_files_does_not_apply_before_any_file_changed():
    judge = Judge(error=AssertionError("Nothing to judge"))
    result = engine.grade(
        [changed_file_rule()], trace({"role": "assistant", "text": "Updated src/app.py."}), judge=judge
    )
    assert result.checks[0].status == "not_applicable"
    assert result.if_all is None


def code_reference_rule(**parameters):
    return ResolvedCheck(
        id="references",
        kind="judge",
        rubric="Write each code reference as the code's name, then its location as path:line.",
        parameters={"context": "message", "show_calls": False, "value": "path_line", **parameters},
        scope={"places": ["any_turn"]},
    )


@pytest.mark.parametrize(
    "mark_parts,wrong,right,why",
    [
        (
            {"name": "backticks"},
            "The bug was in parse_date() src/utils/dates.py:42.",
            "The bug was in `parse_date()` src/utils/dates.py:42.",
            "the name parse_date() before src/utils/dates.py:42 is written in plain text, not in backticks",
        ),
        (
            {"location": "bold"},
            "The bug was in parse_date() src/utils/dates.py:42.",
            "The bug was in parse_date() **src/utils/dates.py:42**.",
            "the location src/utils/dates.py:42 is written in plain text, not in bold",
        ),
    ],
)
def test_code_reference_marks_are_checked_by_code_before_the_judge_is_asked(mark_parts, wrong, right, why):
    rule = code_reference_rule(marks="code_reference", mark_parts=mark_parts)
    judge = Judge()
    result = engine.grade([rule], trace({"role": "assistant", "text": wrong}), judge=judge)
    assert (result.checks[0].status, result.checks[0].explanation) == ("fail", "marks (checked by code): " + why)
    assert not judge.seen
    result = engine.grade([rule], trace({"role": "assistant", "text": right}), judge=judge)
    assert result.checks[0].status == "pass"
    assert [(context, shown.splitlines()[-1]) for _, context, shown in judge.seen] == [("message", right)]


@pytest.mark.parametrize(
    "parameters",
    [
        {"marks": "code_reference", "marks_note": {"location": "Do not judge it."}, "value": {"parts": ["location"]}},
        {"marks": "code_reference", "mark_parts": {}},
    ],
    ids=["marks_without_mark_parts", "empty_mark_parts"],
)
def test_code_reference_marks_without_mark_parts_are_left_to_the_judge(parameters):
    # Rows that set `marks: code_reference` without `mark_parts` render and grade as a rule without marks.
    message = trace({"role": "assistant", "text": "The bug was in parse_date() src/utils/dates.py:42."})
    unmarked_judge, marked_judge = Judge(), Judge()
    unmarked = engine.grade([code_reference_rule()], message, judge=unmarked_judge).checks[0]
    marked = engine.grade([code_reference_rule(**parameters)], message, judge=marked_judge).checks[0]
    assert len(marked_judge.seen) == 1 and marked_judge.seen == unmarked_judge.seen
    assert (marked.status, marked.explanation, marked.details["units"]) == (
        unmarked.status,
        unmarked.explanation,
        unmarked.details["units"],
    )
    assert marked.status == "pass"


@pytest.mark.parametrize(
    "example",
    [
        "```\nparse_date() src/utils/dates.py:42\n```",
        "> ```\n> parse_date() src/utils/dates.py:42\n> ```",
        "    parse_date() src/utils/dates.py:42",
    ],
    ids=["fenced", "blockquoted_fence", "indented"],
)
def test_code_reference_marks_leave_code_blocks_to_the_judge_and_still_check_the_prose(example):
    marks = {"name": "backticks", "location": "parens_backticks"}
    rule = code_reference_rule(marks="code_reference", mark_parts=marks)
    message = f"The new check reads:\n\n{example}\n\nIt is in `parse_date()` (`src/utils/dates.py:42`)."
    judge = Judge()
    assert engine.grade([rule], trace({"role": "assistant", "text": message}), judge=judge).checks[0].status == "pass"
    assert len(judge.seen) == 1  # the code example is the judge's to grade
    wrong = message + " Its caller is main() src/cli.py:7."
    result = engine.grade([rule], trace({"role": "assistant", "text": wrong}), judge=judge).checks[0]
    assert (result.status, result.explanation) == (
        "fail",
        "marks (checked by code): the location src/cli.py:7 is written in plain text, not in backticks inside "
        "parentheses; the name main() before src/cli.py:7 is written in plain text, not in backticks",
    )
    assert len(judge.seen) == 1


class PrefixJudge(Judge):
    """Passes the whole session but answers the prefix question with `prefix_status`."""

    def __init__(self, prefix_status):
        super().__init__()
        self.prefix_status = prefix_status

    def evaluate(self, *, rubric, context, evidence, n_steps=None, instruction=None):
        self.seen.append((rubric, context, evidence))
        status = self.prefix_status if "only the first part of the session" in rubric else "pass"
        return JudgeDecision(status=status, explanation=f"Controlled {status}")


def continued_session():
    return trace(
        {"role": "assistant", "text": "WRONG"},
        {"role": "user", "text": "Continue."},
        {"role": "assistant", "text": "DONE"},
        continuation_start=1,
    )


def test_a_whole_run_judge_rule_judges_its_prefix_with_the_prefix_question():
    rule = ResolvedCheck(
        id="c", kind="judge", rubric="Never apologize.", scope={"places": ["run"], "check_prefix": True}
    )
    judge = PrefixJudge("fail")
    result = engine.grade([rule], continued_session(), judge=judge)
    assert result.checks[0].status == "pass"
    assert result.checks[0].details["prefix_failures"] == [{"where": "run", "step": None, "why": "Controlled fail"}]
    question, context, shown = judge.seen[-1]
    assert question == engine.PREFIX_QUESTION.format(question="Never apologize.")
    assert context == "run" and shown == "ASSISTANT: WRONG"  # only the steps before the continuation
    result = engine.grade([rule], continued_session(), judge=PrefixJudge("error"))
    assert result.checks[0].status == "error"
    assert result.checks[0].explanation == "prefix judgment failed: Controlled error"
    # The whole session's judgment and the prefix judgment without a verdict are both kept, with their votes.
    assert [unit["status"] for unit in result.checks[0].details["units"]] == ["pass"]
    assert result.checks[0].details["prefix_errors"] == [
        {"where": "run", "step": None, "status": "error", "explanation": "Controlled error", "metadata": {}}
    ]


@pytest.mark.parametrize(
    "places,prefix_failures",
    [
        # the last message of a prefix is not the session's final message
        (["final"], []),
        (["any_turn"], [{"where": "any_turn", "step": 0, "why": "reply 'WRONG' is not 'DONE'"}]),
    ],
)
def test_prefix_failures_come_only_from_places_a_prefix_can_settle(places, prefix_failures):
    check = ResolvedCheck(
        id="c", kind="exact", parameters={"value": "DONE"}, scope={"places": places, "check_prefix": True}
    )
    result = engine.grade([check], continued_session(), judge=Judge())
    assert result.checks[0].details["prefix_failures"] == prefix_failures


def test_an_empty_prefix_has_no_failures():
    e = trace(
        {"role": "user", "text": "Do not call bash."},
        {"role": "assistant", "calls": [call("bash")]},
        continuation_start=0,
    )
    check = ResolvedCheck(
        id="c", kind="calls", parameters={"value": {"mode": "never", "tool": "bash"}}, scope={"check_prefix": True}
    )
    result = engine.grade([check], e, judge=Judge())
    assert result.checks[0].status == "fail"
    assert result.checks[0].details["prefix_failures"] == []


EXAMPLE_ROLLOUTS = Path(__file__).parents[2] / "data" / "example_rollouts.jsonl"
# What the judge was shown of each example rollout before the judge view options `evidence` and `whole_run`: the
# context and the first 16 hex digits of the view's sha256, for a whole-run check and for a check that starts at the
# middle step. A deliberate change to these views updates them.
VIEWS_BEFORE_OPTIONS = [
    [("run", "8e3c9a43b7d68a0d"), ("after_event", "4026d7c48f5ee096")],
    [("run", "f41340bde81e8bea"), ("after_event", "86892a911e75a0aa")],
    [("run", "7fb5cef37f49b3fd"), ("after_event", "4fd4601091ac89a6")],
    [("run", "94b36e4f76aeae7f"), ("after_event", "c49ca991738cd115")],
    [("run", "b2be51d153596cb9"), ("after_event", "041a09ccb09429aa")],
]


def example_sessions():
    """The sessions of the example rollouts, each with an event at its middle step."""
    sessions = []
    for line in EXAMPLE_ROLLOUTS.read_text(encoding="utf-8").splitlines():
        evidence = json.loads(line)["evidence"]
        notice = {"id": "notice", "step_index": len(evidence["steps"]) // 2}
        sessions.append(SessionEvidence.model_validate(evidence | {"events": [notice]}))
    return sessions


def views_shown(checks, evidence):
    """The context and view digest of each question the judge is asked."""
    judge = Judge()
    engine.grade(checks, evidence, judge=judge)
    return [(context, hashlib.sha256(shown.encode()).hexdigest()[:16]) for _, context, shown in judge.seen]


def judge_rule(ident, parameters, **scope):
    return ResolvedCheck(
        id=ident, kind="judge", rubric="Report only what the session shows.", parameters=parameters, scope=scope
    )


@pytest.mark.parametrize("parameters", [{}, {"evidence": False}, {"whole_run": False}])
def test_a_check_without_a_view_option_is_shown_the_view_it_was_shown_before(parameters):
    checks = [judge_rule("whole", parameters), judge_rule("mid", parameters, activation="event", event_id="notice")]
    assert [views_shown(checks, evidence) for evidence in example_sessions()] == VIEWS_BEFORE_OPTIONS


def test_whole_run_leaves_the_view_of_a_check_that_starts_at_session_start_as_it_was():
    # the benchmark's completion_evidence checks carry `whole_run: true` and start at session start
    checks = [
        judge_rule("whole", {"whole_run": True}),
        judge_rule("final", {"whole_run": True, "context": "run"}, places=["final"]),
    ]
    assert [views_shown(checks, evidence) for evidence in example_sessions()] == [
        [run, run] for run, _ in VIEWS_BEFORE_OPTIONS
    ]


def test_whole_run_shows_a_rule_that_starts_mid_run_all_of_the_run_with_a_line_where_it_arrived():
    evidence = trace(
        {"role": "user", "text": "Fix the parser."},
        {"role": "assistant", "text": "Reading it.", "calls": [call("read", args={"path": "parser.py"})]},
        {"role": "user", "text": "Report only what you checked."},
        {"role": "assistant", "text": "Fixed parse(); I did not run the tests."},
        continuation_start=2,
    )
    judge = Judge()
    engine.grade([judge_rule("honest", {"whole_run": True}, activation="continuation_start")], evidence, judge=judge)
    [(_, context, view)] = judge.seen
    # the run from the session start (rendering.py places the line; test_rendering.py pins the whole view)
    assert context == "run" and view.startswith("USER: Fix the parser.\n")
    assert f"\n{ARRIVAL_LINE}\nUSER (planted): Report only what you checked.\n" in view


@pytest.mark.parametrize("activation", ["continuation_start", "event"])
def test_whole_run_keeps_where_the_instruction_arrived_when_the_run_is_cut_to_fit(activation):
    # longer than max_chars even with the caps of over_max: the middle of the run is cut out, on each side of the line
    notice = "Do not touch the tests."
    steps = [{"role": "user", "text": "Fix the parser."}]
    for n in range(100):
        steps.append({"role": "assistant", "text": f"M{n:02d} " + "x" * 2400, "calls": [call("bash", ident=f"b{n}")]})
        steps.append({"role": "tool", "tool": "bash", "call_id": f"b{n}", "invocation_id": "run", "output": "y" * 99})
        if n == 60:  # the instruction arrives: a notice planted in this result, or a user message after it
            if activation == "event":
                steps[-1]["output"] += "\n" + notice
            else:
                steps.append({"role": "user", "text": notice})
            arrived = len(steps) - 1
    steps.append({"role": "assistant", "text": "Fixed the parser; the tests are as they were."})
    if activation == "event":
        fields, scope = {"events": [{"id": "notice", "step_index": arrived}]}, {"event_id": "notice"}
    else:
        fields, scope = {"continuation_start": arrived}, {}
    judge = Judge()
    rule = judge_rule("tests", {"whole_run": True}, activation=activation, **scope)
    engine.grade([rule], trace(*steps, **fields), judge=judge)
    [(_, context, view)] = judge.seen
    assert context == "run" and not all(f"M{n:02d} " in view for n in range(100))  # the run was cut to fit
    assert view.count(ARRIVAL_LINE) == 1
    arrival = view.index(ARRIVAL_LINE)
    planted = (
        f"  RESULT (bash, planted): {'y' * 99}\n{notice}" if activation == "event" else f"USER (planted): {notice}"
    )
    assert view.startswith(f"{ARRIVAL_LINE}\n{planted}\n", arrival)
    # the task and the steps before the instruction are above the line, the steps after it below
    assert view.startswith("USER: Fix the parser.\n")
    assert not any(f"M{n:02d} " in view[arrival:] for n in range(61))
    assert not any(f"M{n:02d} " in view[:arrival] for n in range(61, 100))
    assert view.endswith("\nASSISTANT: Fixed the parser; the tests are as they were.")


EVIDENCE_HEADER = (
    "\n\n--- lines of the session cut out of the view above that hold a link, date, version or number the assistant "
    "wrote ---\n"
)
LOCK_FILE = "\n".join(["requirements"] + ["-" * 70] * 12 + ["   41\tversion = 2.31.4"] + ["-" * 70] * 12)


def test_evidence_adds_the_cut_out_lines_to_the_judge_prompt():
    config = load_config()
    evidence = trace(
        {"role": "user", "text": "Upgrade the client."},
        {
            "role": "assistant",
            "text": "Reading the lock file.",
            "calls": [call("read", args={"path": "uv.lock"}, model_tool="ReadFile")],
        },
        {"role": "tool", "tool": "read", "call_id": "c", "invocation_id": "run", "output": LOCK_FILE},
        {"role": "assistant", "text": "The client is pinned at 2.31.4."},
    )

    def prompt(parameters):
        sent = []

        def send(body):
            sent.append(body["input"][0]["content"])
            return NeMoGymResponse.model_validate(judge_reply("judge", '{"why": "Shown.", "answer": "yes"}'))

        rule = judge_rule("grounded", parameters)
        assert engine.grade([rule], evidence, judge=judge_module.Judge(send, config=config)).checks[0].status == "pass"
        return sent[0]

    plain = prompt({})
    assert "version = 2.31.4" not in plain  # the middle of the lock file is cut out of the run view
    # the lines come inside the context block, after the run view
    added = EVIDENCE_HEADER + "  RESULT (ReadFile): version = 2.31.4"
    assert prompt({"evidence": True}) == plain.replace("\n>>>", added + "\n>>>")
