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
import difflib
import json
import sys
from typing import Dict, Iterable, Optional

from nemo_gym._moved_paths import moved_names_getattr
from nemo_gym.utils.text import did_you_mean


def exit_unknown_component(name: str, candidates: Iterable[str], type_label: str) -> None:
    """Print an `unknown <type> '<name>'` error (with a did-you-mean hint) and exit nonzero."""
    import rich

    rich.print(f"[red]Unknown {type_label} '{name}'.[/red]" + did_you_mean(name, candidates))
    sys.exit(1)


def render_component_inspection(
    *,
    json_output: bool,
    name: str,
    type_noun: str,
    domain: Optional[str] = None,
    description: Optional[str] = None,
    details: Dict[str, str],
    usage: Optional[str] = None,
) -> None:
    """Render the uniform ``gym list <type> <name>`` inspect view (or its ``--json`` payload).

    ``details`` is an ordered label -> value mapping (e.g. ``{"config": ..., "agent": ...}``). Text
    sections (domain suffix, description, Details, Usage example) are omitted when empty.
    """
    if json_output:
        print(
            json.dumps(
                {
                    "name": name,
                    "type": type_noun,
                    "domain": domain,
                    "description": description,
                    "details": details,
                    "usage_example": usage,
                }
            )
        )
        return

    from rich.console import Console
    from rich.markup import escape

    # The name and section titles are bold; all dynamic text is escaped so `[...]` in a description or
    # value isn't parsed as Rich markup.
    header = f"The [bold]{escape(name)}[/bold] {escape(type_noun)}"
    if domain:
        header += f" (domain: {escape(domain)})"
    sections = [header]
    if description:
        sections.append(escape(description))
    if details:
        body = "\n".join(f"{escape(label)}: {escape(str(val))}" for label, val in details.items())
        sections.append(f"[bold]Details:[/bold]\n{body}")
    if usage:
        sections.append(f"[bold]Usage example:[/bold]\n{escape(usage)}")
    # `soft_wrap` so long descriptions/paths aren't reflowed to the console width (esp. when piped);
    # `highlight=False` so only our explicit bold applies (no auto-styling of parens/numbers/paths).
    Console().print("\n\n".join(sections), soft_wrap=True, highlight=False)


def print_no_matches(component_type: str, query: Optional[str]) -> None:
    """Print the standard 'nothing to show' message for a `gym list`/`gym search` command.

    ``component_type`` is the plural noun (``benchmarks``, ``environments``, ...). Keeps the message
    and styling identical across every listing.
    """
    import rich

    if query:
        rich.print(f"[yellow]No {component_type} match '{query}'.[/yellow]")
    else:
        rich.print(f"[yellow]No {component_type} found.[/yellow]")


def fuzzy_matches(query: str, *fields: str) -> bool:
    """Whether `query` fuzzily matches any of `fields`: a substring or a close difflib match (token-aware).

    The shared matcher behind `gym search <type> <query>` across every component type.
    """
    needle = query.lower()
    for field in fields:
        if not field:
            continue
        haystack = field.lower()
        if needle in haystack:
            return True
        tokens = haystack.replace("_", " ").replace("-", " ").split()
        if difflib.get_close_matches(needle, [haystack, *tokens], n=1, cutoff=0.70):
            return True
    return False


def print_rich_table(table) -> None:
    """Print a Rich table without truncating cells when standard output is piped.

    Rich normally renders redirected output with an 80-column console.
    `FORCE_COLOR` can also make Rich report a pipe as a terminal.
    Use the stream's actual TTY status so redirected output preserves every cell.
    """

    from rich.console import Console

    console = Console()
    if not console.file.isatty():
        # Rich clamps measurements to the console width.
        # An explicit height prevents TERM=dumb from replacing the requested width with 80.
        height = console.height
        natural_width = Console(width=10**6, height=height).measure(table).maximum
        console = Console(width=natural_width, height=height)
    console.print(table)


def exit_cleanly_on_config_error(fn):
    """Decorator: turn user-facing ConfigError into a clean message + non-zero exit.

    Config mistakes (missing/typo'd config_paths, malformed config_paths, nothing configured to
    run) should fail fast with an actionable message, not a Python traceback. Unexpected errors
    still propagate normally. An error that carries a registered ``failure_kind`` is also recorded
    for the guard of an orchestrated job's next segment (see ``record_failure_kind``).
    """
    from functools import wraps

    @wraps(fn)
    def wrapper(*args, **kwargs):
        import rich
        from rich.markup import escape

        from nemo_gym.config.config_types import ConfigError
        from nemo_gym.rollouts.rollout_recovery import IncompleteEvaluationError

        try:
            return fn(*args, **kwargs)
        except BaseException as e:
            if getattr(e, "failure_kind", None) is not None:
                # The driver step of a resumable job hands the kind to the guard of its next segment.
                from nemo_gym.eval.recovery.markers import record_failure_kind

                record_failure_kind(e)
            # A message can carry an override or command to copy, such as `++<key>=<value>`. soft_wrap keeps
            # each line whole instead of breaking it at the console width (80 columns when output is piped), and
            # highlight=False keeps rich from styling parts of it.
            console = rich.get_console()
            if isinstance(e, IncompleteEvaluationError):
                console.print(
                    f"[yellow]Evaluation incomplete:[/yellow] {escape(str(e))}", soft_wrap=True, highlight=False
                )
                raise SystemExit(e.exit_code) from None
            if isinstance(e, ConfigError):
                # escape() so '[...]' in the message (e.g. config_paths examples) isn't eaten as rich markup.
                console.print(f"[red]Error:[/red] {escape(str(e))}", soft_wrap=True, highlight=False)
                raise SystemExit(1)
            code = getattr(e, "stop_exit_code", None) if isinstance(e, RuntimeError) else None
            if code is None:
                raise
            # A typed stop (for example a head server that never answered): exit with its code, not a traceback.
            console.print(f"[red]Stopped:[/red] {escape(str(e))}", soft_wrap=True, highlight=False)
            raise SystemExit(code) from None

    return wrapper


def exit_cleanly_on_job_error(fn):
    """Decorator: turn a `gym job` command's expected failure (unknown id, unreachable scheduler, missing log)
    into a message on stderr and a non-zero exit, so stdout stays clean for `--json`."""
    from functools import wraps

    @wraps(fn)
    def wrapper(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except (ValueError, RuntimeError, FileNotFoundError) as e:
            print(f"Error: {e}", file=sys.stderr)
            raise SystemExit(1)

    return wrapper


# Names that moved to other modules stay importable from here until their removal release; see nemo_gym/_moved_paths.py.
__getattr__ = moved_names_getattr(__name__)
