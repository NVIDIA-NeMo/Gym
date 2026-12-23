# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import re
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]


def read(path: str) -> str:
    return (REPO_ROOT / path).read_text()


class TestFernDocsLinks(unittest.TestCase):
    def test_model_call_capture_leads_with_a_copy_paste_consumer_workflow(self):
        for version in ("latest", "v0.5.0", "v0.5.1"):
            with self.subTest(version=version):
                guide = read(f"fern/versions/{version}/pages/model-server/model-call-capture.mdx")

                workflow = guide.index("## Run an evaluation with capture")
                author_guidance = guide.index("## If you build a custom agent")
                self.assertLess(workflow, author_guidance)
                self.assertIn("gym env start \\", guide)
                self.assertIn("++observability_enabled=true", guide)
                self.assertIn("++model_call_capture_dir=", guide)
                self.assertIn("gym eval run --no-serve \\", guide)
                self.assertIn("results/mcqa_rollouts.jsonl", guide)

    def test_model_call_capture_shows_the_rollout_attachment_shape(self):
        for version in ("latest", "v0.5.0", "v0.5.1"):
            guide = read(f"fern/versions/{version}/pages/model-server/model-call-capture.mdx")

            with self.subTest(version=version):
                self.assertIn('"ng_model_call_capture": {', guide)
                self.assertIn('"gaps": [', guide)
                for metric in (
                    "num_calls",
                    "tokens_in",
                    "tokens_out",
                    "tokens_reasoning",
                    "tokens_total",
                    "latency_total_ms",
                ):
                    self.assertIn(f'"{metric}":', guide)
                self.assertIn("<rollout_id>.capture.jsonl", guide)

    def test_model_call_capture_labels_the_raw_record_as_synthetic(self):
        for version in ("latest", "v0.5.0", "v0.5.1"):
            with self.subTest(version=version):
                guide = read(f"fern/versions/{version}/pages/model-server/model-call-capture.mdx")

                self.assertIn("The following synthetic record shows the exact persisted field shape.", guide)

    def test_model_call_capture_routes_agent_observations_to_the_rollout_evidence_guide(self):
        guide = read("fern/versions/latest/pages/model-server/model-call-capture.mdx")

        self.assertNotIn("Currently, only `claude_code_agent`", guide)
        self.assertIn("/main/observability/rollout-evidence", guide)

    def test_model_call_capture_config_table_gives_the_capture_dir_no_default(self):
        guide = read("fern/versions/latest/pages/model-server/model-call-capture.mdx")
        row = next(line for line in guide.splitlines() if line.startswith("| `model_call_capture_dir` |"))
        _, _, _, default, description, _ = row.split("|")

        self.assertEqual("—", default.strip())
        self.assertIn("Required when `observability_enabled` is true.", description)

    def test_model_call_capture_links_global_config_fields_to_the_configuration_reference(self):
        guide = read("fern/versions/latest/pages/model-server/model-call-capture.mdx")
        section = guide[guide.index("## Configure capture") : guide.index("## If you build a custom agent")]

        self.assertIn("](/main/reference/configuration)", section)

    def test_model_call_capture_gives_each_routing_helper_a_table_row(self):
        guide = read("fern/versions/latest/pages/model-server/model-call-capture.mdx")
        section = guide[guide.index("## If you build a custom agent") : guide.index("## Add agent-side evidence")]

        for helper in ("url_path_for_run", "url_path_for_request", "base_url_for_run", "rollout_id_from_run"):
            with self.subTest(helper=helper):
                self.assertRegex(section, rf"(?m)^\| `{helper}\(")

    def test_model_call_capture_title_matches_every_link_that_names_the_page(self):
        pages = REPO_ROOT / "fern/versions/latest/pages"
        guide = read("fern/versions/latest/pages/model-server/model-call-capture.mdx")
        labels = {
            (path.relative_to(pages).as_posix(), label)
            for path in pages.rglob("*.mdx")
            for label in re.findall(r"\[([^\]]+)\]\((?:/main)?/model-server/model-call-capture[)#]", path.read_text())
            if label.lower() == "model-call capture"
        }

        self.assertIn('title: "Model-Call Capture"', guide)
        self.assertTrue(labels)
        # Mid-sentence prose may use the lowercase common noun; a label that names the page uses its title.
        self.assertEqual(
            set(), {item for item in labels if item[1] not in ("Model-Call Capture", "model-call capture")}
        )

    def test_latest_docs_explain_kill_shaped_failures_in_plain_language(self):
        pages = REPO_ROOT / "fern/versions/latest/pages"
        jargon = sorted(
            path.relative_to(pages).as_posix() for path in pages.rglob("*.mdx") if "kill-shaped" in path.read_text()
        )
        metrics = " ".join(read("fern/versions/latest/pages/observability/metrics.mdx").split())

        self.assertEqual([], jargon)
        self.assertIn("a Slurm SIGTERM, a dead Ray actor, or an out-of-memory kill", metrics)

    def test_observability_index_routes_both_observability_families(self):
        overview = read("fern/versions/latest/pages/observability/index.mdx")

        self.assertIn("Rollout evidence", overview)
        self.assertIn("OpenTelemetry", overview)
        self.assertIn("`observability_enabled`", overview)
        self.assertIn("`telemetry.enabled`", overview)
        self.assertIn('href="/main/observability/rollout-evidence"', overview)
        self.assertIn('href="/main/observability/opentelemetry"', overview)

    def test_rollout_evidence_guide_has_a_complete_joined_example(self):
        path = REPO_ROOT / "fern/versions/latest/pages/observability/rollout-evidence.mdx"
        self.assertTrue(path.is_file(), "the task-oriented rollout evidence guide must exist")
        guide = path.read_text()
        match = re.search(
            r"\{/\* joined-rollout-example:start \*/\}\s*```json\s*(.*?)\s*```\s*"
            r"\{/\* joined-rollout-example:end \*/\}",
            guide,
            flags=re.DOTALL,
        )
        self.assertIsNotNone(match, "the joined rollout example must be marked and valid JSON")
        example = json.loads(match.group(1))

        self.assertIn("ng_model_call_capture", example)
        self.assertIn("ng_agent_observations", example)
        trajectory = example["ng_trajectory"]
        self.assertEqual("1.0", trajectory["schema_version"])
        self.assertTrue(trajectory["invocations"])
        self.assertTrue(trajectory["model_calls"])
        self.assertTrue(trajectory["tool_calls"])
        self.assertTrue(trajectory["gaps"])
        self.assertTrue(trajectory["invocations"][0]["model_calls"])
        self.assertEqual(1.0, example["ng_perf"]["token_observability_coverage"])

    def test_rollout_evidence_joined_example_preserves_call_and_tool_relationships(self):
        page = REPO_ROOT / "fern/versions/latest/pages/observability/rollout-evidence.mdx"
        text = page.read_text(encoding="utf-8")
        match = re.search(
            r"\{/\* joined-rollout-example:start \*/\}\s*```json\s*(.*?)\s*```\s*"
            r"\{/\* joined-rollout-example:end \*/\}",
            text,
            flags=re.DOTALL,
        )
        self.assertIsNotNone(match)
        example = json.loads(match.group(1))

        observations = example["ng_agent_observations"]
        invocation = next(record for record in observations["records"] if record["kind"] == "agent_invocation")
        tool = next(record for record in observations["records"] if record["kind"] == "tool_call")
        self.assertEqual({"source", "records", "gaps"}, set(observations))
        self.assertIn("invocation_id", invocation)
        self.assertNotIn("output", tool, "agent-side tool timing does not own model-visible output")

        trajectory = example["ng_trajectory"]
        self.assertEqual(invocation, trajectory["invocations"][0])
        self.assertEqual(invocation["model_calls"][0]["model_call_id"], trajectory["model_calls"][0]["model_call_id"])
        projected_tool = trajectory["tool_calls"][0]
        self.assertEqual(tool, {key: value for key, value in projected_tool.items() if key != "output"})
        output = next(item for item in invocation["conversation"] if item["type"] == "function_call_output")
        self.assertEqual(
            (tool["invocation_id"], tool["tool_call_id"]), (invocation["invocation_id"], output["call_id"])
        )
        self.assertEqual(output["output"], projected_tool["output"])
        self.assertEqual([], trajectory["turns"])
        self.assertIn({"code": "turns_unavailable"}, trajectory["gaps"])

    def test_opentelemetry_has_an_explicit_landing_page(self):
        path = REPO_ROOT / "fern/versions/latest/pages/observability/opentelemetry.mdx"
        self.assertTrue(path.is_file(), "OpenTelemetry guidance must remain available from an explicit landing page")
        guide = path.read_text()

        self.assertIn("nemo-lens", guide)
        self.assertIn("NEMO_GYM_OTEL_EXPORTER", guide)
        self.assertIn("/main/observability/configuration", guide)

    def test_model_server_index_links_model_call_capture(self):
        # Versioned folders are frozen GA snapshots and keep the title they shipped with.
        for version, title in (
            ("latest", "Model-Call Capture"),
            ("v0.5.0", "Model-call capture"),
            ("v0.5.1", "Model-call capture"),
        ):
            with self.subTest(version=version):
                index = read(f"fern/versions/{version}/pages/model-server/index.mdx")

                self.assertIn(f'<Card title="{title}" href="/model-server/model-call-capture">', index)

    def test_development_setup_uses_supported_cold_start_docs_command(self):
        guide = read("fern/versions/latest/pages/contribute/development-setup.mdx")

        self.assertNotIn("`fern docs dev` from the repository root", guide)
        self.assertIn("`make docs`", guide)
        self.assertIn(
            "For local documentation previews, ensure Node.js 22+ is installed.",
            guide,
        )
        self.assertNotIn("(including npm)", guide)
        self.assertIn("`make docs-login`", guide)
        self.assertIn(
            "https://github.com/NVIDIA-NeMo/Gym/blob/main/fern/README.md",
            guide,
        )

    def test_fern_tooling_uses_current_supported_node_version(self):
        package = json.loads(read("fern/package.json"))
        self.assertEqual(">=22", package["engines"]["node"])
        readme = read("fern/README.md")
        self.assertIn(
            "Install Node.js 22+, then install the Fern CLI globally",
            readme,
        )
        self.assertNotIn("(including npm)", readme)

        workflows = (
            ".github/workflows/fern-docs-ci.yml",
            ".github/workflows/publish-fern-docs.yml",
        )
        for workflow in workflows:
            with self.subTest(workflow=workflow):
                self.assertIn("node-version: '22'", read(workflow))

        preview = read(".github/workflows/fern-docs-preview.yml")
        self.assertNotIn("fern-api", preview)
        self.assertNotIn("FERN_TOKEN", preview)

    def test_prerequisites_disclose_default_quickstart_credentials(self):
        prerequisites = read("fern/versions/latest/pages/get-started/prerequisites.mdx")

        self.assertIn("## Quickstart Requirements", prerequisites)
        self.assertIn("OpenAI API key", prerequisites)
        self.assertIn("sufficient usage quota", prerequisites)
        self.assertIn("[Configure Models](/model-server)", prerequisites)
        self.assertIn("hosted provider or a local model", prerequisites)

    def test_main_evaluation_tutorial_links_include_the_tutorials_section(self):
        pages = REPO_ROOT / "fern/versions/latest/pages"
        broken_links = []
        canonical_links = 0

        for page in pages.rglob("*.mdx"):
            for line_number, line in enumerate(page.read_text().splitlines(), start=1):
                if re.search(r'(?:\]\(|href=")/evaluation-tutorials(?:[/#")])', line):
                    broken_links.append(f"{page.relative_to(REPO_ROOT)}:{line_number}")
                canonical_links += line.count("/tutorials/evaluation-tutorials")

        self.assertEqual([], broken_links)
        self.assertGreater(canonical_links, 0)

    def test_main_training_tutorial_links_include_the_tutorials_section(self):
        """`training-tutorials` sits under the same `section: Tutorials` as `evaluation-tutorials`.

        Both therefore publish under `/tutorials/`. `/training-tutorials/...` still resolves
        via a 308 from Fern, but the redirect is not something to rely on, and having the two
        sibling folders linked differently is what makes the prefix look optional.

        No exact link count here: there are enough of these that pinning a total would just
        mean editing this test every time a tutorial gains a cross-reference.
        """
        pages = REPO_ROOT / "fern/versions/latest/pages"
        redirected_links = []
        canonical_links = 0

        for page in pages.rglob("*.mdx"):
            for line_number, line in enumerate(page.read_text().splitlines(), start=1):
                if re.search(r'(?:\]\(|href=")/training-tutorials(?:[/#")])', line):
                    redirected_links.append(f"{page.relative_to(REPO_ROOT)}:{line_number}")
                canonical_links += line.count("/tutorials/training-tutorials")

        self.assertEqual([], redirected_links)
        self.assertGreater(canonical_links, 0)

    def test_v040_evaluation_tutorial_links_stay_in_the_frozen_version(self):
        pages = REPO_ROOT / "fern/versions/v0.4.0/pages"
        versionless_links = []
        versioned_links = 0

        for page in pages.rglob("*.mdx"):
            for line_number, line in enumerate(page.read_text().splitlines(), start=1):
                if re.search(r'(?:\]\(|href=")/evaluation-tutorials(?:[/#")])', line):
                    versionless_links.append(f"{page.relative_to(REPO_ROOT)}:{line_number}")
                versioned_links += line.count("/v0.4.0/tutorials/evaluation-tutorials")

        self.assertEqual([], versionless_links)
        self.assertEqual(5, versioned_links)

    def test_v071_links_stay_in_the_frozen_version(self):
        pages = REPO_ROOT / "fern/versions/v0.7.1/pages"
        moving_links = []

        for page in sorted(pages.rglob("*.mdx")):
            for line_number, line in enumerate(page.read_text().splitlines(), start=1):
                if re.search(r'(?:\]\(|href=")/main/|NVIDIA-NeMo/Gym/(?:blob|tree)/main/', line):
                    moving_links.append(f"{page.relative_to(REPO_ROOT)}:{line_number}")

        self.assertEqual([], moving_links)

    def test_reward_profile_cards_use_the_generated_heading_anchor(self):
        for version in ("latest", "v0.4.0"):
            with self.subTest(version=version):
                pages = REPO_ROOT / f"fern/versions/{version}/pages/evaluation"
                broken_links = []
                expected_target = (
                    "/reference/cli-commands#gym-eval-profile"
                    if version == "latest"
                    else "/v0.4.0/reference/cli-commands#gym-eval-profile"
                )

                for page in pages.rglob("*.mdx"):
                    for line_number, line in enumerate(page.read_text().splitlines(), start=1):
                        if "#eval-profile" in line:
                            broken_links.append(f"{page.relative_to(REPO_ROOT)}:{line_number}")

                self.assertEqual([], broken_links)
                for name in ("index.mdx", "benchmarks.mdx"):
                    self.assertIn(
                        f'<Card title="Reward Profiling" href="{expected_target}">',
                        (pages / name).read_text(),
                    )

    def test_internal_pages_are_linked_by_path_not_by_absolute_url(self):
        """An absolute docs.nvidia.com link pins the reader to the default version.

        Relative paths keep the reader inside the version they are already reading.
        Prose that names the domain without linking to it is fine.

        Scoped to `latest`. The frozen versions carry the same pattern but are left as
        they shipped.
        """
        pages = REPO_ROOT / "fern/versions/latest/pages"
        absolute_links = []

        for page in pages.rglob("*.mdx"):
            for line_number, line in enumerate(page.read_text().splitlines(), start=1):
                if re.search(r'(?:\]\(|href=")https?://docs\.nvidia\.com/nemo/gym', line):
                    absolute_links.append(f"{page.relative_to(REPO_ROOT)}:{line_number}")

        self.assertEqual([], absolute_links)

    def test_cited_resources_server_configs_exist(self):
        """Every `resources_servers/<name>/configs/<file>.yaml` a latest page cites must exist on main.

        `my_weather_tool` is skipped: the single-step environment tutorial has the reader create it.
        Scoped to `latest`. The frozen versions cite paths that have since been renamed.
        """
        pages = REPO_ROOT / "fern/versions/latest/pages"
        tutorial_created = {"my_weather_tool"}
        cited = 0
        missing = []

        for page in pages.rglob("*.mdx"):
            for line_number, line in enumerate(page.read_text().splitlines(), start=1):
                for match in re.finditer(r"resources_servers/([a-z0-9_]+)/configs/[A-Za-z0-9_.-]+\.yaml", line):
                    if match.group(1) in tutorial_created:
                        continue
                    cited += 1
                    if not (REPO_ROOT / match.group(0)).is_file():
                        missing.append(f"{page.relative_to(REPO_ROOT)}:{line_number}: {match.group(0)}")

        self.assertEqual([], missing)
        self.assertGreater(cited, 0)

    def test_private_cli_compat_api_link_redirects_to_the_public_cli_page(self):
        redirects = read("fern/docs.yml")
        expected_redirect = """  - source: "/nemo/gym/nemo-gym/nemo_gym/cli/_compat"
    destination: "/nemo/gym/nemo-gym/nemo_gym/cli\""""

        self.assertIn(expected_redirect, redirects)

    def test_latest_bash_blocks_have_no_placeholders_that_bash_splits(self):
        """Two placeholder shapes that break a pasted block: `{your ...}` (`WANDB_API_KEY={your W&B API key}` runs
        `W&B` as a command; `${Your Username}` is a bad substitution) and a `VAR=<...>` assignment
        (`ACCOUNT=<ACCOUNT_NAME>` is a syntax error).

        Runnable blocks export a sample value first and reference the variable instead. Angle-bracket
        arguments such as `--model <your-model>` are not covered here.
        """
        pages = REPO_ROOT / "fern/versions/latest/pages"
        bash_block = re.compile(r"^```(?:bash|sh|shell)[^\n]*\n(.*?)^```", re.DOTALL | re.MULTILINE)
        placeholders = []

        for page in pages.rglob("*.mdx"):
            for block in bash_block.findall(page.read_text()):
                for line in block.splitlines():
                    if re.search(r"\{[Yy]our [^{}]*\}", line) or re.match(r"\s*(?:export\s+)?\w+=<", line):
                        placeholders.append(f"{page.relative_to(REPO_ROOT)}: {line.strip()}")

        self.assertEqual([], placeholders)

    def test_latest_install_examples_use_the_newest_released_version(self):
        # Bump only after the release is on PyPI and NGC; snapshots can land days earlier (no v0.6.0 NGC image).
        newest = "v0.7.0"
        pages = REPO_ROOT / "fern/versions/latest/pages"
        pins = {
            "get-started/installation.mdx": [
                rf"nemo-gym=={newest[1:]}`",
                rf"nvcr\.io/nvidia/nemo-gym:{newest}\n",
                rf"\nNeMo Gym {newest}\n",
            ],
            "reference/rl-framework-compatibility.mdx": [rf"docker pull nvcr\.io/nvidia/nemo-gym:{newest}\n"],
            "observability/configuration.mdx": [rf"\| `nemo\.gym\.version` \| `{newest[1:]}` \|"],
        }

        for page, patterns in pins.items():
            text = (pages / page).read_text()
            with self.subTest(page=page):
                for pattern in patterns:
                    self.assertRegex(text, pattern)
                stale = re.findall(r"(?:nemo-gym==|nemo-gym:v|NeMo Gym v|`v?)(\d+\.\d+\.\d+)", text)
                self.assertEqual([], [version for version in stale if f"v{version}" != newest])

    def test_latest_dataset_commands_use_a_defined_existing_resource_config(self):
        pages = REPO_ROOT / "fern/versions/latest/pages"
        bash_block = re.compile(r"^```(?:bash|sh|shell)[^\n]*\n(.*?)^```", re.DOTALL | re.MULTILINE)
        problems = []

        for page in pages.rglob("*.mdx"):
            for block in bash_block.findall(page.read_text()):
                defined = re.findall(r'^resource_config_path="([^"]+)"', block, re.MULTILINE)
                if "${resource_config_path}" in block and not defined:
                    problems.append(f"{page.relative_to(REPO_ROOT)}: uses an undefined ${{resource_config_path}}")
                problems += [
                    f"{page.relative_to(REPO_ROOT)}: {path} does not exist"
                    for path in defined
                    if not (REPO_ROOT / path).is_file()
                ]

        self.assertEqual([], problems)

    def test_latest_link_labels_are_titles_not_slugs(self):
        pages = REPO_ROOT / "fern/versions/latest/pages"
        slug_labels = []

        for page in pages.rglob("*.mdx"):
            for label in re.findall(r"\[([a-z0-9]+(?:-[a-z0-9]+)+)\]\(/", page.read_text()):
                slug_labels.append(f"{page.relative_to(REPO_ROOT)}: [{label}]")

        self.assertEqual([], slug_labels)

    def test_latest_pages_do_not_repeat_the_title_as_a_heading(self):
        # Fern renders the frontmatter title as the page heading, so a body "# <title>" shows it twice.
        pages = REPO_ROOT / "fern/versions/latest/pages"
        repeated = []

        for page in sorted(pages.rglob("*.mdx")):
            text = page.read_text()
            title = re.search(r'^title:\s*"?(.*?)"?\s*$', text, re.M)
            if title and re.search(rf"^# {re.escape(title.group(1))}\s*$", text, re.M):
                repeated.append(page.relative_to(pages).as_posix())

        self.assertEqual([], repeated)

    def test_latest_r070_copy_review_items(self):
        pages = REPO_ROOT / "fern/versions/latest/pages"
        faq = (pages / "reference/faq.mdx").read_text()

        self.assertIn("`{hf_organization}/{hf_dataset_prefix}-{domain}-{resources_server OR dataset_name}`", faq)
        self.assertNotIn("Including it assumes", faq)
        self.assertIn("the branch must already exist", faq)
        self.assertIn(
            "does not run an LLM itself; it is orchestration code", (pages / "agent-server/index.mdx").read_text()
        )
        self.assertNotIn(
            "synthetic data generation using",
            (pages / "environment-tutorials/single-step-environment.mdx").read_text(),
        )
        self.assertNotIn("to point to the hostname", (pages / "model-server/vllm.mdx").read_text())
        british = [
            str(page.relative_to(REPO_ROOT)) for page in pages.rglob("*.mdx") if "behaviour" in page.read_text()
        ]
        self.assertEqual([], british)


if __name__ == "__main__":
    unittest.main()
