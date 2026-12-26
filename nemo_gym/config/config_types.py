# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
import warnings
from argparse import ArgumentParser
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from enum import Enum
from pathlib import Path
from typing import Annotated, Any, ClassVar, Dict, List, Literal, Optional, Set, Tuple, Union

import rich
from omegaconf import DictConfig, OmegaConf
from omegaconf.errors import OmegaConfBaseException
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    TypeAdapter,
    ValidationError,
    model_serializer,
    model_validator,
)
from pydantic_core import PydanticUndefined
from rich.markdown import Markdown
from rich.text import Text


########################################
# Base CLI configs
########################################


_COMMAND_LINE_IGNORED: ContextVar[bool] = ContextVar("nemo_gym_command_line_ignored", default=False)


@contextmanager
def ignoring_command_line() -> Iterator[None]:
    """Build CLI config models from their given values alone, for a library caller.

    A CLI config model otherwise reads `--help` from `sys.argv` and prints its help and exits on it. A program that
    uses Gym as a library has its own command line, which Gym must neither read nor exit on.
    """
    token = _COMMAND_LINE_IGNORED.set(True)
    try:
        yield
    finally:
        _COMMAND_LINE_IGNORED.reset(token)


class BaseNeMoGymCLIConfig(BaseModel):
    @model_validator(mode="before")
    @classmethod
    def pre_process(cls, data):
        if _COMMAND_LINE_IGNORED.get():
            return data
        parser = ArgumentParser(add_help=False)
        parser.add_argument("-h", "--help", action="store_true")
        args, _ = parser.parse_known_args()

        if not (args.help or data.get("h") or data.get("help")):
            return data

        rich.print(f"""Displaying help for [bold]{cls.__name__}[/bold]
""")
        # We use __doc__ directly here since inspect.getdoc will inherit the doc from parent classes.
        class_doc = cls.__doc__
        if class_doc:
            rich.print(f"""[bold]Description[/bold]
-----------
{class_doc.strip()}
""")
            # Render docstring as Markdown
            md = Markdown(class_doc.strip())
            rich.print(md)

        fields = cls.model_fields.items()
        if fields:
            rich.print("""[bold]Parameters[/bold]
----------""")

            prefixes: List[Text] = []
            suffixes: List[Text] = []
            for field_name, field in fields:
                description_str = field.description if field.description else ""

                # Not sure if there is a better way to get this annotation_str, e.g. using typing.get_args or typing.get_origin
                annotation_str = (
                    field.annotation.__name__ if isinstance(field.annotation, type) else str(field.annotation)
                )
                annotation_str = annotation_str.replace("typing.", "")

                # Add default value information if available
                if field.default is not PydanticUndefined and field.default is not None:
                    default_str = f" [default: {field.default}]"
                    description_str = description_str + default_str if description_str else default_str.strip()
                elif field.default_factory is not None:
                    default_str = " [default: <factory>]"
                    description_str = description_str + default_str if description_str else default_str.strip()
                elif field.default is PydanticUndefined and field.is_required():
                    default_str = " [required]"
                    description_str = description_str + default_str if description_str else default_str.strip()

                prefixes.append(Text.from_markup(f"- [blue]{field_name}[/blue] [yellow]({annotation_str})[/yellow]"))
                suffixes.append(description_str)

            max_prefix_length = max(map(len, prefixes))
            ljust_length = max_prefix_length + 3
            for prefix, suffix in zip(prefixes, suffixes):
                prefix.align("left", ljust_length)
                rich.print(prefix + suffix)
        else:
            print("There are no arguments to this CLI command!")

        # Exit after help is printed.
        exit()


########################################
# Server references
#
# We enable servers to reference other servers. The way they do so is through these schemas below.
########################################


class ModelServerRef(BaseModel):
    type: Literal["responses_api_models"]
    name: str


class ResourcesServerRef(BaseModel):
    type: Literal["resources_servers"]
    name: str


class AgentServerRef(BaseModel):
    type: Literal["responses_api_agents"]
    name: str


class EnvironmentServerRef(BaseModel):
    type: Literal["environment_servers"]
    name: str


ServerRef = ModelServerRef | ResourcesServerRef | AgentServerRef | EnvironmentServerRef
ServerRefTypeAdapter = TypeAdapter(ServerRef)


def is_server_ref(config_dict: DictConfig) -> Optional[ServerRef]:
    try:
        return ServerRefTypeAdapter.validate_python(config_dict)
    except ValidationError:
        return None


class ConfigError(Exception):
    """Base for user-facing configuration errors.

    These represent actionable user mistakes (typos, missing files, malformed input) rather than
    internal bugs. The CLI catches `ConfigError` and prints just the message — no traceback —
    while still leaving them as ordinary exceptions so callers like `validate` can catch and
    format them.
    """


class ConfigPathNotFoundError(ConfigError, FileNotFoundError):
    """A `config_paths` entry could not be found in the cwd or the Gym install location."""


class MalformedConfigPathsError(ConfigError, ValueError):
    """`config_paths` was not a list of paths (e.g. a scalar string was passed)."""


class HeadServerConfigMalformedError(ConfigError, ValueError):
    """`head_server` is not a mapping, or a field has the wrong type (e.g. a non-integer `port` from a `++head_server.port=` override)."""


class NoServerInstancesError(ConfigError, ValueError):
    """A run was requested but the merged config defines no server instances to start."""


class ConfigMissingValuesError(ConfigError, ValueError):
    """One or more required config values are still unset (OmegaConf '???') after merging."""


class ConfigInterpolationError(ConfigError, ValueError):
    """An `${...}` interpolation references a key that is not present in the merged config."""


class ServerRefNotFoundError(ConfigError, ValueError):
    """A server cross-reference points to an instance that is not defined in the merged config."""


class InheritPathNotFoundError(ConfigError, ValueError):
    """An `_inherit_from` / swap / copy directive references a config path that does not exist."""


class InheritCycleError(ConfigError, ValueError):
    """`_inherit_from` / copy directives form a cycle, so no config in it has a base to start from."""


class AlmostServerError(ConfigError, ValueError):
    """One or more server blocks are almost-servers (right shape, failed validation) and
    `error_on_almost_servers` is set, so the run is aborted."""


class EnvironmentServerConfigError(ConfigError, ValueError):
    """An Environment Server block fails its server's own config class, which its launch would reject."""


class AgentWithoutEnvironmentServerError(ConfigError, ValueError):
    """An agent instance has no environment server."""


class AmbiguousEnvironmentServerError(ConfigError, ValueError):
    """Rows route by an agent that more than one environment server fronts."""


class AmbiguousAgentRenameError(ConfigError, ValueError):
    """An environment server references an agent inherited by several new instances."""


class AmbiguousResourcesRenameError(ConfigError, ValueError):
    """An environment server references resources inherited by several new instances."""


class AgentCompositionError(ConfigError, ValueError):
    """A standalone agent config could not be composed onto the merged config's agent instances."""


class UnsupportedAgentPairingError(ConfigError, ValueError):
    """The selected agent is not one the environment's resources server declares support for."""


class UnsupportedModelPairingError(ConfigError, ValueError):
    """The selected model server is not one the environment's resources server declares support for."""


class UnsupportedAgentOverrideError(ConfigError, ValueError):
    """A command line override configures an agent that no instance ends up running."""


class HeadServerUnreachableError(ConfigError, ValueError):
    """Nothing answered at the configured head server address, so the merged config could not be fetched
    from it (the head server is not running, or `head_server.host` / `head_server.port` point elsewhere)."""


class PromptConfigMalformedError(ConfigError, ValueError):
    """A prompt config file is not valid YAML, or is not a mapping with a `user` template (and an optional `system`
    one)."""


########################################
# Dataset configs for handling and upload/download
########################################


class UploadJsonlDatasetGitlabConfig(BaseNeMoGymCLIConfig):
    """
    Upload a local jsonl dataset artifact to Gitlab.

    Examples:

    ```bash
    gym dataset upload --storage gitlab \
        +dataset_name=example_multi_step \
        +version=0.0.1 \
        +input_jsonl_fpath=data/train.jsonl
    ```
    """

    dataset_name: str = Field(description="The dataset name.")
    version: str = Field(description="The version of this dataset. Must be in the format `x.x.x`.")
    input_jsonl_fpath: str = Field(description="Path to the jsonl file to upload.")


class JsonlDatasetGitlabIdentifer(BaseModel):
    dataset_name: str
    version: str
    artifact_fpath: str


class DownloadJsonlDatasetGitlabConfig(JsonlDatasetGitlabIdentifer, BaseNeMoGymCLIConfig):
    """
    Download a JSONL dataset from GitLab Model Registry.

    Examples:

    ```bash
    gym dataset download --storage gitlab \
        +dataset_name=example_multi_step \
        +version=0.0.1 \
        +artifact_fpath=train.jsonl \
        +output_fpath=data/train.jsonl
    ```
    """

    dataset_name: str = Field(description="The dataset name.")
    version: str = Field(description="The version of this dataset. Must be in the format `x.x.x`.")
    artifact_fpath: str = Field(description="The filepath to the artifact to download.")
    output_fpath: str = Field(description="Where to save the downloaded dataset.")


class DeleteJsonlDatasetGitlabConfig(BaseNeMoGymCLIConfig):
    """
    Delete a dataset from GitLab Model Registry (prompts for confirmation).

    Examples:

    ```bash
    gym dataset rm +dataset_name=old_dataset
    ```
    """

    dataset_name: str = Field(description="Name of the dataset to delete from GitLab.")


class JsonlDatasetHuggingFaceIdentifer(BaseModel):
    repo_id: str = Field(description="The repo id.")
    artifact_fpath: Optional[str] = Field(
        default=None,
        description="Path to specific file in HuggingFace repo (e.g., 'train.jsonl'). If omitted, load_dataset will be used with split.",
    )


class BaseUploadJsonlDatasetHuggingFaceConfig(BaseNeMoGymCLIConfig):
    """
    Upload a JSONL dataset to HuggingFace Hub with automatic naming based on domain and resources server.

    Examples:

    ```bash
    resource_config_path="resources_servers/example_multi_step/configs/example_multi_step.yaml"
    gym dataset upload \
        +dataset_name=my_dataset \
        +input_jsonl_fpath=data/train.jsonl \
        +resource_config_path=${resource_config_path}
    ```
    """

    # Must match `nemo_gym.config.global_config.HF_TOKEN_KEY_NAME`
    hf_token: str = Field(description="HuggingFace API token for authentication.")
    hf_organization: str = Field(description="HuggingFace organization name where dataset will be uploaded.")
    hf_collection_name: str = Field(description="HuggingFace collection name for organizing datasets.")
    hf_collection_slug: str = Field(description="Alphanumeric collection slug found at the end of collection URI.")
    dataset_name: Optional[str] = Field(
        default=None, description="Name of the dataset (will be combined with domain and resources server name)."
    )
    input_jsonl_fpath: str = Field(description="Path to the local jsonl file to upload.")
    resource_config_path: str = Field(
        description="Path to resources server config file (used to extract domain for naming convention)."
    )
    hf_dataset_prefix: str = Field(
        default="Nemotron-RL", description="Prefix prepended to dataset name (default: 'NeMo-Gym')."
    )
    split: Literal["train", "validation", "test"] = Field(
        default="train",
        description="Dataset split type (e.g., 'train', 'validation', 'test'). Format validation only applies to 'train' splits.",
    )
    create_pr: bool = Field(
        default=False,
        description="Create a pull request instead of pushing directly. Required for repos where you do not have write access.",
    )
    revision: Optional[str] = Field(
        default=None,
        description="Git revision (branch name) to upload to. Use the same revision for multiple files to upload to the same PR. If not provided with create_pr=True, a new branch/PR will be created automatically.",
    )
    commit_message: Optional[str] = Field(
        default=None, description="Custom commit message. If not provided, HuggingFace auto-generates one."
    )
    commit_description: Optional[str] = Field(
        default=None, description="Optional commit description with additional context."
    )


class UploadJsonlDatasetHuggingFaceConfig(BaseUploadJsonlDatasetHuggingFaceConfig):
    """
    Upload a JSONL dataset to HuggingFace Hub and automatically delete from GitLab after successful upload.

    This command always deletes the dataset from GitLab after uploading to HuggingFace.
    Use `gym dataset upload` if you want optional deletion control.

    Examples:

    ```bash
    resource_config_path="resources_servers/example_multi_step/configs/example_multi_step.yaml"
    gym dataset migrate \
        +dataset_name=my_dataset \
        +input_jsonl_fpath=data/train.jsonl \
        +resource_config_path=${resource_config_path}
    ```
    """

    forbidden_fields: ClassVar[Set[str]] = {"delete_from_gitlab"}

    @model_validator(mode="before")
    def check_forbidden_fields(cls, data):
        if isinstance(data, dict) or hasattr(data, "keys"):
            forbidden = cls.forbidden_fields.intersection(set(data.keys()))
            if forbidden:
                raise ValueError(f"Forbidden fields present: {forbidden}")
        return data


class UploadJsonlDatasetHuggingFaceMaybeDeleteConfig(BaseUploadJsonlDatasetHuggingFaceConfig):
    """
    Upload a JSONL dataset to HuggingFace Hub with optional GitLab deletion after successful upload.

    Examples:

    ```bash
    resource_config_path="resources_servers/example_multi_step/configs/example_multi_step.yaml"
    gym dataset upload \
        +dataset_name=my_dataset \
        +input_jsonl_fpath=data/train.jsonl \
        +resource_config_path=${resource_config_path} \
        +delete_from_gitlab=true
    ```
    """

    delete_from_gitlab: Optional[bool] = Field(
        default=False, description="Delete the dataset from GitLab after successful upload to HuggingFace."
    )


class DownloadJsonlDatasetHuggingFaceConfig(JsonlDatasetHuggingFaceIdentifer, BaseNeMoGymCLIConfig):
    """
    Download a JSONL dataset from HuggingFace Hub to local filesystem.

    Examples:

    ```bash
    gym dataset download \
        +repo_id=NVIDIA/NeMo-Gym-Math-example_multi_step-v1 \
        +artifact_fpath=train.jsonl \
        +output_fpath=data/train.jsonl
    ```
    """

    output_dirpath: Optional[str] = Field(
        default=None,
        description="Directory to save the downloaded dataset. Files will be named {split}.jsonl. If split is omitted, all available splits are downloaded.",
    )
    output_fpath: Optional[str] = Field(
        default=None,
        description="Exact local file path where the downloaded dataset will be saved. Requires `artifact_fpath` or `split`. Overrides output_dirpath.",
    )
    # Must match `nemo_gym.config.global_config.HF_TOKEN_KEY_NAME`
    hf_token: Optional[str] = Field(default=None, description="HuggingFace API token for authentication.")
    split: Optional[Literal["train", "validation", "test"]] = Field(
        default=None, description="Dataset split to download. Omit to download all available splits."
    )

    @model_validator(mode="after")
    def check_output_path(self) -> "DownloadJsonlDatasetHuggingFaceConfig":
        if not self.output_dirpath and not self.output_fpath:
            raise ValueError("Either output_dirpath or output_fpath must be provided")
        if self.output_dirpath and self.output_fpath:
            raise ValueError("Cannot specify both output_dirpath and output_fpath")
        if self.artifact_fpath and self.split:
            raise ValueError(
                "Cannot specify both artifact_fpath and split. Use artifact_fpath for targeting a raw file, or split for structured datasets."
            )
        # Prevent output_fpath without split when not using artifact_fpath
        if self.output_fpath and not self.split and not self.artifact_fpath:
            raise ValueError(
                "When using output_fpath without artifact_fpath, split must be specified. Use output_dirpath to download all splits."
            )
        return self


DatasetType = Union[Literal["train"], Literal["validation"], Literal["example"]]
# The license values a dataset may declare, here and in a Harbor dataset's `[gym]` table.
DatasetLicense = Union[
    Literal["Apache 2.0"],
    Literal["MIT"],
    Literal["Creative Commons Attribution 4.0 International"],
    Literal["Creative Commons Attribution-ShareAlike 4.0 International"],
    Literal["CC-BY-SA-4.0 AND LicenseRef-OpenMDW-1.1"],
    Literal["CC BY-SA 4.0"],
    Literal["CC BY-NC 3.0"],
    Literal["NVIDIA Internal Use Only, Do Not Distribute"],
    Literal["NVIDIA Evaluation Dataset License Agreement"],
    Literal["TBD"],
    Literal["GNU General Public License v3.0"],
]


class GitlabDatasetSource(BaseModel):
    """Unified ``source:`` for a dataset fetched from the GitLab model registry."""

    type: Literal["gitlab"]
    dataset_name: str
    version: str
    artifact_fpath: str


class HuggingFaceDatasetSource(BaseModel):
    """Unified ``source:`` for a dataset fetched from the HuggingFace Hub."""

    type: Literal["huggingface"]
    repo_id: str
    artifact_fpath: Optional[str] = None


# One discriminated `source:` block replaces the parallel gitlab_identifier / huggingface_identifier
# fields; `type` selects the backend so it's unambiguous which fields apply.
DatasetSource = Annotated[Union[GitlabDatasetSource, HuggingFaceDatasetSource], Field(discriminator="type")]


class Domain(str, Enum):
    """The capability a resources server primarily evaluates or trains.

    Pick the single domain that best fits the task. If several seem to apply, choose the most
    specific one (e.g. prefer `math` or `coding` over `agent`); use `other` only when none
    of the specific values fit. The values:

    - `math`                  — mathematical problem solving (e.g. AIME, MATH, GSM8K).
    - `coding`                — code generation, repair, or execution (e.g. SWE-bench, LiveCodeBench).
    - `agent`                 — multi-step, tool-using / environment-interacting tasks (e.g. tau2,
      workplace_assistant). Prefer a more specific value when the task is really math/coding/etc.
    - `knowledge`             — factual or domain-knowledge question answering (e.g. GPQA, MMLU).
    - `instruction_following` — adherence to explicit formatting/constraints (e.g. IFEval).
    - `long_context`          — reasoning over long inputs (e.g. RULER, long-document QA).
    - `safety`                — refusing harmful content / resisting jailbreaks & prompt injection.
    - `games`                 — interactive game environments (e.g. blackjack, tetris).
    - `translation`           — machine translation quality (e.g. WMT).
    - `asr`                   — speech recognition and speech transcription (e.g. LibriSpeech, the Open ASR leaderboard,
      meeting transcription).
    - `audio_understanding`   — audio question answering and reasoning over speech, sound and music (e.g. MMAU-Pro,
      AIR-Bench, VoiceBench).
    - `e2e`                   — end-to-end pipelines spanning multiple capabilities at once.
    - `rlhf`                  — preference / reward-model / LLM-as-judge evaluations.
    - `other`                 — catch-all when no specific domain above applies.
    """

    MATH = "math"
    CODING = "coding"
    AGENT = "agent"
    KNOWLEDGE = "knowledge"
    INSTRUCTION_FOLLOWING = "instruction_following"
    LONG_CONTEXT = "long_context"
    SAFETY = "safety"
    GAMES = "games"
    TRANSLATION = "translation"
    ASR = "asr"
    AUDIO_UNDERSTANDING = "audio_understanding"
    E2E = "e2e"
    RLHF = "rlhf"
    OTHER = "other"


class DatasetConfig(BaseModel):
    name: str
    type: DatasetType
    jsonl_fpath: str
    prepare_script: Optional[Path] = None
    prepare_project: Optional[Path] = None
    # Optional `uv pip install` arguments, preserved for existing preparation configs.
    prepare_dependencies: List[str] = Field(default_factory=list)
    taskset: Optional[str] = Field(
        default=None,
        min_length=1,
        description=(
            "Names this dataset's tasks; every result records it in `_ng_taskset`. When `environment_server_routes` "
            "lists it, the dataset's rows become episode requests for that Environment Server, which also carry it in "
            "`task_id.taskset`; otherwise they stay flat rows and route as before."
        ),
    )

    num_repeats: int = Field(default=1, ge=1)
    # Unified, self-describing dataset source. Prefer this over the legacy *_identifier fields below.
    source: Optional[DatasetSource] = None
    # Deprecated: kept working (and back-filled from/into `source`) for backward compatibility.
    gitlab_identifier: Optional[JsonlDatasetGitlabIdentifer] = None
    huggingface_identifier: Optional[JsonlDatasetHuggingFaceIdentifer] = None
    license: Optional[DatasetLicense] = None
    # Catalog metadata a dataset may declare about itself (a Harbor dataset's `[gym]` table writes them into
    # its generated entry): the capability it evaluates, whether its rewards were baselined and reviewed,
    # and the harnesses it admits. Left out of dumps when unset, so existing metrics sidecars do not churn.
    domain: Optional[Domain] = Field(default=None, exclude_if=lambda value: value is None)
    verified: Optional[bool] = Field(default=None, exclude_if=lambda value: value is None)
    allowed_agents: Optional[List[str]] = Field(default=None, exclude_if=lambda value: value is None)

    @model_serializer(mode="wrap")
    def _omit_empty_preparation_fields(self, handler: Any) -> dict[str, Any]:
        data = handler(self)
        if self.prepare_script is None:
            data.pop("prepare_script", None)
        if self.prepare_project is None:
            data.pop("prepare_project", None)
        if not self.prepare_dependencies:
            data.pop("prepare_dependencies", None)
        return data

    @model_validator(mode="after")
    def check_train_validation_sets(self) -> "DatasetConfig":
        if self.type in ["train", "validation"]:
            assert self.license is not None, f"A license is required for {self.name}"

        return self

    @model_validator(mode="after")
    def normalize_dataset_source(self) -> "DatasetConfig":
        """Reconcile the unified `source:` with the legacy `*_identifier` fields.

        The unified `source:` block is mutually exclusive with the legacy identifiers. The two
        legacy identifiers may still be set together (a gitlab-primary / huggingface-fallback pair
        selected at download time by `config.data_source`) for backward compatibility. A legacy
        identifier emits a deprecation warning and, when a single backend is given, is mirrored into
        `source`; conversely a `source:` is mirrored back into the matching legacy field so existing
        consumers that read `gitlab_identifier`/`huggingface_identifier` keep working.
        """
        legacy_specified = [
            name
            for name, value in (
                ("gitlab_identifier", self.gitlab_identifier),
                ("huggingface_identifier", self.huggingface_identifier),
            )
            if value is not None
        ]
        if self.source is not None and legacy_specified:
            raise ValueError(
                f"Specify a dataset source once for '{self.name}': set only one of "
                f"['source', {', '.join(repr(name) for name in legacy_specified)}]. "
                "Prefer the unified `source:` block."
            )

        if self.source is not None:
            # `source:` was used: back-fill the matching legacy field for existing consumers.
            fields = self.source.model_dump(exclude={"type"})
            if isinstance(self.source, GitlabDatasetSource):
                self.gitlab_identifier = JsonlDatasetGitlabIdentifer(**fields)
            else:
                self.huggingface_identifier = JsonlDatasetHuggingFaceIdentifer(**fields)
            return self

        if not legacy_specified:
            return self

        warnings.warn(
            f"{' and '.join(f'`{name}`' for name in legacy_specified)} "
            f"{'is' if len(legacy_specified) == 1 else 'are'} deprecated for dataset "
            f"'{self.name}'; prefer the unified `source:` block.",
            DeprecationWarning,
            stacklevel=2,
        )
        # Mirror a single legacy identifier into `source`. When both are set (primary + fallback),
        # the single discriminated `source:` can't represent both, so leave it unset and keep the
        # legacy fields as the source of truth.
        if len(legacy_specified) == 1:
            if self.gitlab_identifier is not None:
                self.source = GitlabDatasetSource(type="gitlab", **self.gitlab_identifier.model_dump())
            else:
                self.source = HuggingFaceDatasetSource(type="huggingface", **self.huggingface_identifier.model_dump())

        return self


class BenchmarkDatasetConfig(BaseModel):
    name: str
    type: Literal["benchmark"]
    jsonl_fpath: Path
    # The script `gym eval prepare` runs to write `jsonl_fpath`. A materialized dataset (`gym eval run <task
    # folder>`) writes its rows as part of the run that generates its entry and declares none; collate then only
    # asks for a prepare step when the rows file is missing.
    prepare_script: Optional[Path] = None
    taskset: Optional[str] = Field(
        default=None,
        min_length=1,
        description=(
            "Names this dataset's tasks; every result records it in `_ng_taskset`. When `environment_server_routes` "
            "lists it, the dataset's rows become episode requests for that Environment Server, which also carry it in "
            "`task_id.taskset`; otherwise they stay flat rows and route as before."
        ),
    )
    prompt_config: Optional[Path] = None
    num_repeats: int = Field(default=1, ge=1)
    # Isolated project containing the committed dependency lock for preparation.
    prepare_project: Optional[Path] = None
    # Optional `uv pip install` arguments, preserved for existing preparation configs.
    # Catalog metadata, as on `DatasetConfig`. A benchmark needs no license, and in-repo benchmark entries
    # spell theirs freely, so `license` stays an ignored extra here as it always was.
    domain: Optional[Domain] = Field(default=None, exclude_if=lambda value: value is None)
    verified: Optional[bool] = Field(default=None, exclude_if=lambda value: value is None)
    allowed_agents: Optional[List[str]] = Field(default=None, exclude_if=lambda value: value is None)
    # `uv pip install` arguments the prepare script needs, installed before it is
    # imported. Without this a benchmark whose prepare pulls something Gym does
    # not otherwise depend on has to shell out to pip mid-prepare to get it.
    prepare_dependencies: List[str] = Field(default_factory=list)
    agent: Optional[str] = Field(
        default=None,
        description=(
            "Agent instance that runs this benchmark (a top-level key of the merged config). "
            "Only needed when the config is ambiguous: the dataset is declared on a resources "
            "server that several agents reference. The pin must name one of those agents — rows "
            "are dispatched along the agent -> resources server edge, so any other value is a "
            "config error. Unambiguous configs resolve without it. A dataset whose taskset "
            "`environment_server_routes` lists routes to that Environment Server, not an agent, and cannot set it."
        ),
    )


########################################
# Base server config classes
########################################


class BaseServerConfig(BaseModel):
    host: str
    port: int
    num_workers: Optional[int] = None
    # Overrides the top-level `uvicorn_reuse_port` for this server when set.
    uvicorn_reuse_port: Optional[bool] = None


class BaseRunServerConfig(BaseServerConfig):
    entrypoint: str
    domain: Optional[Domain] = None  # Only required for resources servers


class BaseRunServerInstanceConfig(BaseRunServerConfig):
    name: str  # This name is unique at runtime.


########################################
# Server type and server instance configs
########################################


class BaseRunServerTypeConfig(BaseRunServerConfig):
    model_config = ConfigDict(extra="allow")

    host: Optional[str] = None
    port: Optional[int] = None

    datasets: Optional[List[Union[DatasetConfig, BenchmarkDatasetConfig]]] = None


class BaseServerTypeConfig(BaseModel):
    SERVER_TYPE: ClassVar[
        Union[
            Literal["responses_api_models"],
            Literal["resources_servers"],
            Literal["responses_api_agents"],
            Literal["environment_servers"],
        ]
    ]


class ResponsesAPIModelServerTypeConfig(BaseServerTypeConfig):
    SERVER_TYPE: ClassVar[Literal["responses_api_models"]] = "responses_api_models"

    model_config = ConfigDict(extra="allow")

    responses_api_models: Dict[str, BaseRunServerTypeConfig] = Field(min_length=1, max_length=1)


class ResourcesServerTypeConfig(BaseServerTypeConfig):
    SERVER_TYPE: ClassVar[Literal["resources_servers"]] = "resources_servers"

    model_config = ConfigDict(extra="allow")

    resources_servers: Dict[str, BaseRunServerTypeConfig] = Field(min_length=1, max_length=1)


class ResponsesAPIAgentServerTypeConfig(BaseServerTypeConfig):
    SERVER_TYPE: ClassVar[Literal["responses_api_agents"]] = "responses_api_agents"

    model_config = ConfigDict(extra="allow")

    responses_api_agents: Dict[str, BaseRunServerTypeConfig] = Field(min_length=1, max_length=1)


class EnvironmentServerTypeConfig(BaseServerTypeConfig):
    SERVER_TYPE: ClassVar[Literal["environment_servers"]] = "environment_servers"

    model_config = ConfigDict(extra="allow")

    environment_servers: dict[str, BaseRunServerTypeConfig] = Field(min_length=1, max_length=1)


ServerTypeConfig = Union[
    ResponsesAPIModelServerTypeConfig,
    ResourcesServerTypeConfig,
    ResponsesAPIAgentServerTypeConfig,
    EnvironmentServerTypeConfig,
]


class BaseServerInstanceConfig(BaseServerTypeConfig):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    name: str
    server_type_config_dict: DictConfig = Field(exclude=True)

    @model_validator(mode="after")
    def validate_domain_for_resources_server(self) -> "BaseServerInstanceConfig":
        config = self.get_inner_run_server_config()
        if self.SERVER_TYPE == "resources_servers":
            assert config.domain is not None, "A domain is required for resources servers."
        else:
            # Remove domain field from Model and Agent servers.
            if hasattr(config, "domain"):
                del config.domain
        return self

    def get_server_ref(self) -> ServerRef:
        return is_server_ref({"type": self.SERVER_TYPE, "name": self.name})

    def get_inner_run_server_config_dict(self) -> DictConfig:
        server_type_name = list(getattr(self, self.SERVER_TYPE))[0]
        return self.server_type_config_dict[self.SERVER_TYPE][server_type_name]

    def get_inner_run_server_config(self) -> BaseRunServerTypeConfig:
        return list(getattr(self, self.SERVER_TYPE).values())[0]

    @property
    def datasets(self) -> Optional[List[Union[DatasetConfig, BenchmarkDatasetConfig]]]:
        return self.get_inner_run_server_config().datasets


class ResponsesAPIModelServerInstanceConfig(ResponsesAPIModelServerTypeConfig, BaseServerInstanceConfig):
    pass


class ResourcesServerInstanceConfig(ResourcesServerTypeConfig, BaseServerInstanceConfig):
    pass


class ResponsesAPIAgentServerInstanceConfig(ResponsesAPIAgentServerTypeConfig, BaseServerInstanceConfig):
    pass


class EnvironmentServerInstanceConfig(EnvironmentServerTypeConfig, BaseServerInstanceConfig):
    pass


ServerInstanceConfig = Union[
    ResponsesAPIModelServerInstanceConfig,
    ResourcesServerInstanceConfig,
    ResponsesAPIAgentServerInstanceConfig,
    EnvironmentServerInstanceConfig,
]
ServerInstanceConfigTypeAdapter = TypeAdapter(ServerInstanceConfig)


def _container_with_resolved_datasets(server_type_config_dict: DictConfig) -> Dict[str, Any]:
    """Resolve dataset entries in their rooted config while leaving other server fields unresolved.

    Typed dataset consumers need concrete paths and repeat counts. A dataset list that cannot
    resolve yet stays unresolved, so unused datasets can depend on values supplied later.
    Preserve independently resolvable benchmark paths even when another dataset field is deferred.
    """
    from nemo_gym.config.global_config import SERVER_TYPE_KEYS

    server_values = OmegaConf.to_container(server_type_config_dict)
    for server_kind, instances in server_type_config_dict.items_ex(resolve=False):
        if server_kind not in SERVER_TYPE_KEYS or not isinstance(instances, DictConfig):
            continue
        for instance_name, instance in instances.items_ex(resolve=False):
            if not isinstance(instance, DictConfig):
                continue
            try:
                datasets = instance.get("datasets")
            except OmegaConfBaseException:
                continue
            if not OmegaConf.is_config(datasets):
                continue
            try:
                server_values[server_kind][instance_name]["datasets"] = OmegaConf.to_container(datasets, resolve=True)
                continue
            except OmegaConfBaseException:
                pass
            # Benchmark Path fields must still resolve individually when an unrelated
            # entry cannot resolve. Do not mutate the original interpolation nodes.
            raw_datasets = server_values[server_kind][instance_name]["datasets"]
            if not isinstance(raw_datasets, list):
                continue
            for index, raw_dataset in enumerate(raw_datasets):
                try:
                    dataset = datasets[index]
                except OmegaConfBaseException:
                    continue
                try:
                    if not OmegaConf.is_config(dataset):
                        continue
                    raw_datasets[index] = OmegaConf.to_container(dataset, resolve=True)
                    continue
                except OmegaConfBaseException:
                    pass
                if isinstance(raw_dataset, dict) and raw_dataset.get("type") == "benchmark":
                    for field in ("jsonl_fpath", "prepare_script", "prompt_config", "prepare_project"):
                        if field not in dataset:
                            continue
                        try:
                            resolved = dataset[field]
                        except OmegaConfBaseException:
                            # Unused datasets may depend on variables supplied only at evaluation time.
                            continue
                        server_values[server_kind][instance_name]["datasets"][index][field] = resolved
    return server_values


def maybe_get_server_instance_config(
    name: str, server_type_config_dict: Any
) -> Tuple[Optional[ServerInstanceConfig], Optional[ValidationError]]:
    """Returns ServerInstanceConfig if a valid server, otherwise None with error details"""
    if not isinstance(server_type_config_dict, DictConfig):
        return None, None

    maybe_server_instance_config_dict = {
        "name": name,
        "server_type_config_dict": server_type_config_dict,
        **_container_with_resolved_datasets(server_type_config_dict),
    }
    try:
        config = ServerInstanceConfigTypeAdapter.validate_python(maybe_server_instance_config_dict)
        return config, None
    except ValidationError as e:
        return None, e


def is_almost_server(server_type_config_dict: Any) -> bool:
    """Detects if a config looks like a server but might fail validation."""
    from nemo_gym.config.global_config import ENTRYPOINT_KEY_NAME, SERVER_TYPE_KEYS

    if not isinstance(server_type_config_dict, DictConfig):
        return False

    # Check for server type.
    has_server_type = any(key in server_type_config_dict for key in SERVER_TYPE_KEYS)

    if not has_server_type:
        return False

    # Check for entrypoint presence.
    for server_type_key in SERVER_TYPE_KEYS:
        if server_type_key in server_type_config_dict:
            inner_dict = server_type_config_dict[server_type_key]
            if isinstance(inner_dict, DictConfig):
                for config in inner_dict.values():
                    if isinstance(config, DictConfig) and ENTRYPOINT_KEY_NAME in config:
                        return True

    return False


########################################
# Train dataset configs
########################################

AGENT_REF_KEY = "agent_ref"


########################################
# Exporter backends
########################################


class RunExportConfig(BaseNeMoGymCLIConfig):
    """Settings every `gym eval export` exporter takes; each exporter model adds its own."""

    rollouts_jsonl_fpath: Path


class ExporterConfig(BaseModel):
    """Credentials and run identity for one exporter backend.

    The exporter registry validates these against the global config to decide which backends to
    open, which is why they live here rather than next to the backend: checking availability must
    not require importing a tracking SDK.
    """

    @property
    def is_available(self) -> bool:
        """Whether every field the backend needs to connect is set."""
        raise NotImplementedError


REMOVED_ROLLOUT_OPTIONS = {
    "retry_invalid_judge_responses": (
        "A verifier that cannot produce a usable judgement now returns a `judge_failed` row; recover those "
        "with `gym eval reverify --judge-failed-only`."
    ),
}


class RemovedRolloutOptionsMixin(BaseModel):
    """Reject rollout options that no longer exist, which pydantic would otherwise drop without a word."""

    @model_validator(mode="before")
    @classmethod
    def reject_removed_rollout_options(cls, data):
        # The CLI passes an OmegaConf DictConfig, which is a Mapping but not a dict.
        if isinstance(data, Mapping):
            for name, hint in REMOVED_ROLLOUT_OPTIONS.items():
                if name in data:
                    raise ConfigError(f"`{name}` was removed. {hint}")
        return data


DEPRECATED_UPLOAD_ROLLOUTS_KEY = "upload_rollouts_to_wandb"


class UploadRolloutsConfigMixin(BaseModel):
    """`upload_rollouts` plus back-compat for the W&B-specific name it replaced.

    The flag gates rollout upload for every configured exporter, not just W&B, so the old name is
    accepted for one deprecation cycle and mapped onto the new field.
    """

    upload_rollouts: bool = Field(
        default=True,
        description=(
            "Upload the rollouts to every configured exporter. Sometimes this should be off "
            "because the rollouts are massive. Default: True"
        ),
    )

    @model_validator(mode="before")
    @classmethod
    def map_deprecated_upload_rollouts(cls, data):
        if not isinstance(data, dict) or DEPRECATED_UPLOAD_ROLLOUTS_KEY not in data:
            return data

        data = dict(data)
        legacy = data.pop(DEPRECATED_UPLOAD_ROLLOUTS_KEY)
        warnings.warn(
            f"`{DEPRECATED_UPLOAD_ROLLOUTS_KEY}` is deprecated; use `upload_rollouts`, which "
            "gates rollout upload for every configured exporter.",
            DeprecationWarning,
            stacklevel=2,
        )
        # An explicit `upload_rollouts` wins, so callers can migrate without removing the old key.
        data.setdefault("upload_rollouts", legacy)
        return data


class WANDBConfig(ExporterConfig):
    wandb_project: Optional[str] = None
    wandb_name: Optional[str] = None
    wandb_api_key: Optional[str] = None

    @property
    def is_available(self) -> bool:
        # If global_config recursively hide secrets is called, the api key will be set to ****
        return self.wandb_project and self.wandb_name and self.wandb_api_key and self.wandb_api_key != "****"


class MLFlowConfig(ExporterConfig):
    """Also used for the GitLab model registry, which needs only the URI and token."""

    mlflow_tracking_uri: Optional[str] = None
    mlflow_tracking_token: Optional[str] = None
    mlflow_experiment_name: Optional[str] = None
    mlflow_run_name: Optional[str] = None
    mlflow_run_description: Optional[str] = None
    mlflow_run_tags: Dict[str, str] = Field(default_factory=dict)

    @property
    def is_available(self) -> bool:
        # The token is optional: unauthenticated tracking servers are possible.
        return (
            self.mlflow_tracking_uri
            and self.mlflow_experiment_name
            and self.mlflow_run_name
            and self.mlflow_tracking_token != "****"
        )


########################################
# Aggregate Metrics
########################################


class AggregateMetricsRequest(BaseModel):
    """POST body for /aggregate_metrics.

    Each item is a stripped verify response dict containing at minimum:
    - TASK_INDEX_KEY_NAME: int
    - "reward": float
    """

    verify_responses: List[Dict[str, Any]]


class AggregateMetrics(BaseModel):
    """Response from /aggregate_metrics.

    Flat string keys for direct logging to W&B/MLflow.
    """

    group_level_metrics: List[Dict[str, Any]] = Field(
        default_factory=list,
        description="Per-task metrics (one dict per task) from RewardProfiler baseline stats.",
    )
    agent_metrics: Dict[str, Any] = Field(
        default_factory=dict,
        description="Overall metrics across all rollouts (RewardProfiler baseline + compute_metrics).",
    )
    key_metrics: Dict[str, Any] = Field(
        default_factory=dict,
        description="Headline metrics for this benchmark. Subset of agent_metrics.",
    )
    perf_summary: Optional[Dict[str, Any]] = Field(
        default=None,
        description=(
            "Cross-rollout efficiency stats aggregated from each rollout's ng_perf field. "
            "Absent (not null-valued keys) when no rollout in this batch carried ng_perf, "
            "i.e. observability was disabled for the whole run."
        ),
    )
    repeat_level_metrics: List[Dict[str, Any]] = Field(
        default_factory=list,
        description="Per-repeat summary stats (one dict per rollout_index).",
    )


########################################
# Model Call Capture
########################################

# Per-rollout model-call correlation.
# Callers place the rollout id in the model-server URL.
# The capture middleware in models/model_call_capture.py strips this prefix before routing.
ROLLOUT_PATH_PREFIX = "ng-rollout"
TOKEN_CAPTURE_PATH_SEGMENT = "training-token-capture"
TRACE_CONTEXT_PATH_SEGMENT = "ng-trace"
# Sampling values for a model call, or `null`, placed after the other prefixes (nemo_gym/core/model_call_sampling.py).
MODEL_SAMPLING_PATH_SEGMENT = "ng-sampling"

# The listen backlog of every Gym server socket, above uvicorn's default of 2048.
# A burst of new connections at Gym's concurrency then waits in the queue rather than on TCP retransmission backoff.
# The kernel caps it at net.core.somaxconn.
DEFAULT_UVICORN_BACKLOG = 16384
