# Source: https://github.com/NVIDIA-NeMo/Gym/blob/25e48058628ac6fc2c55e7008f0fe890fe929635/responses_api_agents/saas_bench_agent/benchmark_v11/saas_bench/v5_exploration_guided/workflow_prompts.py; license Apache-2.0.
# Original NVIDIA extension revision: 9b8b72b0c8950a9eb5ca50a7d75f26e072c56130; source path: saas_bench/v5_exploration_guided/workflow_prompts.py.
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# NVIDIA-qualified adaptations and byte identities are recorded in runtime-manifest.json.
"""Topology-specific workflow design instructions."""

SERIAL_VERSION = "two_app_serial_v3_property_to_write"
SERIAL_CONTRACT = "property_to_write_v1"
SERIAL_PROMPT = """TWO-APP SERIAL WORKFLOW DESIGN
Use exactly two assigned apps, A then B, to teach cross-app navigation and data
handoff. A performs CREATE, READ or UPDATE on an object. Obtain a current property
of that object. B MUST use this actual property in a CREATE or UPDATE operation
on an object in B. B's primary task must NEVER be read-only. Supporting reads,
navigation, prerequisite inspection and persisted readback in B are allowed.
The B create/update step must directly consume the A property through a typed
step_output input, with any deterministic derivation declared explicitly.

Do NOT reject a pair because its apps have unrelated real-world domains, because
people would not normally use them together, or because a label/text transfer is
simple. OpenEMR -> farmOS is allowed. Names, titles, descriptions, notes, dates,
counts and other compatible observed properties are legitimate handoffs. A
property used to name a destination object qualifies when name entry and saving
are evidenced. Prefer similar object/field semantics when available, but do not
require a shared business purpose. The dependency is real when changing A's
current property changes what B must create/update. Do not hard-code the old
exploration value as B's input or merely mention A in prose.

Use VALID SUB-PARTS of each exploration, not necessarily the whole trajectory.
Include only the operations needed for this handoff and its completion. Preserve
DEPENDENCY CLOSURE: recursively include every creation, read, transformation and
setup that a chosen action needs, unless an observed fresh baseline prerequisite
explicitly supplies it. If creating object B uses an earlier object A, include
A's creation and any needed readback first. Omitting unrelated later objects or
optional follow-ups is encouraged. Never discard a prerequisite just to shorten
a workflow. Declare depends_on for every step; include its typed step_output and
prerequisite-setup dependencies. Cite own-app browser evidence for every action.

Finish all A operations before switching to B. Each step declares action_type:
create|read|update|derive and purpose:task_action|setup|verification|derive.
The handoff object names exact producer_step/output and consumer_step/input.
The consumer must be action_type create or update and purpose task_action.
A's producer may be a derive step only when its declared dependency chain leads
to a current A object property. Matching inputs and outputs use matching types.
Do not invent operations, fields, files, export/import paths or historical IDs.
Text entry can transfer a scalar property without any file/export operation.
Recreate transient prerequisites using supported operations before using them.
End after B's created/updated result has persisted and been read back with the
actual transferred value. Include private completion checks for both apps and
handoff fidelity. Do not append independent extra tasks.

Return workflow_type:two_app_serial, serial_handoff_contract:property_to_write_v1,
an explicit handoff, and subtasks:[]. Return workflow:null only if the evidence
cannot support an actual property-to-create/update handoff with its dependencies;
explain the specific missing property, write operation or prerequisite. Unusual
real-world app combinations are NEVER a reason to return workflow:null.
"""

INDEPENDENT_VERSION = "two_app_independent_v2_counterfactual_scope"
INDEPENDENT_PROMPT = """TWO-APP INDEPENDENT WORKFLOW DESIGN
Design one workflow with exactly TWO INDEPENDENT SUBTASKS, one in each assigned app.
The topology is parallel/independent, never serial. Treat the supplied explorations
as evidence of available app operations, not as an instruction to connect their data.

Independence test: if either subtask and its app were removed, the other subtask
must still be fully executable and have the same completion criteria. Either
execution order must work. Each subtask owns its inputs, prerequisites, setup,
operations, outputs and persisted readback. A within-app step_output dependency
is allowed; a cross-app data or control dependency is forbidden. Do not copy a
record, file, identifier, value or output between apps, require completion of the
other subtask, or invent a shared prerequisite to disguise a serial handoff.

Use the exact two assigned apps, and ground every selected operation in its own
app's exploration citations. Choose a useful supported subset from EACH source.
Do not invent files, records, app capabilities, hidden state or prerequisites.
Explicitly include supported recreation of transient objects when needed; do not
assume historical IDs are still present. Preserve task-essential names and values
when grounding an observed example. Keep the overall objective clear without
adding an artificial cross-app narrative or an extra subtask.

Return workflow_type: two_app_independent and handoff: null. Supply exactly two
subtasks with unique id, assigned app, self-contained objective and the exact
step_ids belonging to that app. Cover every workflow step exactly once. Every
typed input must be a local literal, own-app prerequisite or own-app earlier
step_output. Both subtasks need complete observable final outcomes and their own
private verification checks. End after BOTH outcomes are read back; do not add
optional browsing, follow-up work or a third app. If either exploration cannot
support a useful independent subtask, return workflow:null and a brief reason.
"""


THREE_INDEPENDENT_VERSION = "three_app_independent_v1"
THREE_INDEPENDENT_PROMPT = """THREE-APP INDEPENDENT WORKFLOW DESIGN
Use EXACTLY THREE assigned distinct apps, A, B and C, with exactly one complete
independent subtask in each app. This is a bundle of three unrelated tasks,
NOT a serial workflow, shared project or data-transfer task. Each subtask must
remain fully executable and useful if BOTH other subtasks/apps were removed.
No output, created object, identifier, extracted value, file, prerequisite or
completion event from one app may be needed by another app. Never invent a
common artifact or shared dependency to connect the apps. A shared literal
string alone is not a handoff, but independent app-local values are preferred.

Return workflow_type=three_app_independent, handoff:null, and EXACTLY THREE
subtasks. Each subtask owns all and only its own app's steps. Execution may be
A/B/C, B/C/A or any other order; subtask success must not depend on that order.
App-local dependencies are allowed and must be explicit typed step_output or
prerequisite bindings. No cross-app dependency, including implicit prose, is
allowed. Do not reject a triplet because the apps have unrelated real-world
domains; independence is intentional. Do not add a fourth app.

Use a valid useful sub-part of EACH accepted exploration, retaining dependency
closure: if a chosen action depends on an earlier creation/setup, include that
setup or cite an actually observed reproducible baseline prerequisite in the
SAME app. CREATE, READ and UPDATE subtasks are all allowed when supported.
Do not assume historical temporary objects, IDs, files or artifacts are present.
Cite the assigned exploration's actual browser tool IDs for every operation.
Each subtask needs its own complete observable outcome, persisted readback where
applicable, and private verification checks. Stop once ALL THREE requested
subtasks are complete; no optional follow-up work. If any assigned exploration
cannot support a grounded independent subtask, return workflow:null with a
brief reason instead of silently dropping an app or inventing evidence.
"""
