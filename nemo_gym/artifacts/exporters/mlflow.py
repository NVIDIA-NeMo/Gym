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
import hashlib
import json
import logging
import tempfile
from collections import Counter
from collections.abc import Iterable, Mapping
from itertools import batched
from os import environ
from pathlib import Path
from time import gmtime, strftime, time
from typing import Any, ClassVar, Iterator, Optional

import orjson
from mlflow import MlflowClient
from mlflow.entities import Metric, Param, RunTag
from mlflow.exceptions import MlflowException
from mlflow.utils.validation import (
    MAX_ENTITY_KEY_LENGTH,
    MAX_METRICS_PER_BATCH,
    MAX_PARAM_VAL_LENGTH,
    MAX_PARAMS_TAGS_PER_BATCH,
    MAX_TAG_VAL_LENGTH,
)
from omegaconf import DictConfig, OmegaConf

from nemo_gym.artifacts.exporters import run_failed
from nemo_gym.artifacts.exporters.base import (
    BaseExporter,
    _artifact_version,
    _live_run_id,
    _upload_intent,
    _write_marker_atomically,
)
from nemo_gym.artifacts.exporters.metrics import (
    _ELISION_MARKER as _ELISION_MARKER,
)
from nemo_gym.artifacts.exporters.metrics import (
    _INVALID_KEY_CHARS as _INVALID_KEY_CHARS,
)
from nemo_gym.artifacts.exporters.metrics import (
    _LEADING_DOTS as _LEADING_DOTS,
)
from nemo_gym.artifacts.exporters.metrics import (
    _canonical_mlflow_key,
    flatten_aggregate_metrics,
    health_source_artifacts,
)
from nemo_gym.artifacts.exporters.metrics import (
    _elide_key as _elide_key,
)
from nemo_gym.artifacts.exporters.metrics import (
    _normalize_key_path as _normalize_key_path,
)
from nemo_gym.artifacts.exporters.mlflow_config import MLflowExportConfig
from nemo_gym.artifacts.run_artifacts import RunArtifacts
from nemo_gym.config.config_types import ConfigError, MLFlowConfig, RunExportConfig, UploadRolloutsConfigMixin
from nemo_gym.config.global_config import ROLLOUT_INDEX_KEY_NAME, TASK_INDEX_KEY_NAME, TASKSET_STAMP_KEY_NAME
from nemo_gym.config.secret_utils import hide_secrets_in_container
from nemo_gym.utils.path_utils import task_selection_path_for
from nemo_gym.utils.task_ids import read_task_selection_record, task_ids_digest, task_selection


logger = logging.getLogger(__name__)


def _flatten_config(value: Any, prefix: str = "") -> Iterator[tuple[str, Any]]:
    """Yield (dotted_key, leaf) pairs. MLflow params are flat, unlike W&B's nested config."""
    if isinstance(value, dict):
        for key, inner in value.items():
            yield from _flatten_config(inner, f"{prefix}.{key}" if prefix else str(key))
    elif isinstance(value, list):
        for index, inner in enumerate(value):
            yield from _flatten_config(inner, f"{prefix}[{index}]")
    elif prefix:
        yield prefix, value


def _sanitize_key(key: str) -> Optional[str]:
    """Map a metric/param/tag name onto what MLflow accepts: character set, path shape, length.

    Gym emits names MLflow rejects, e.g. `pass@1` from pass@k metrics. Returns None for a name
    made only of separators, leaving nothing to sanitize into. Dropping that one entry is
    deliberate: MLflow rejects an entire `log_batch` when any single name is invalid.
    """
    sanitized = _canonical_mlflow_key(key, limit=MAX_ENTITY_KEY_LENGTH)
    if not sanitized:
        logger.warning(f"Dropping entry {key!r}: nothing is left of the name once sanitized.")
        return None
    return sanitized


def _config_payload(config_dict: DictConfig) -> dict[str, Any]:
    """The delivered JSON configuration, refusing keys that collide when encoded as strings."""

    def unique_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"MLflow configuration keys collide after JSON encoding: {key!r}")
            result[key] = value
        return result

    encoded = orjson.dumps(OmegaConf.to_container(config_dict, resolve=False), option=orjson.OPT_NON_STR_KEYS)
    return json.loads(encoded, object_pairs_hook=unique_keys)


class MLflowExporter(BaseExporter):
    """MLflow backend.

    Configured by `mlflow_tracking_uri`, `mlflow_experiment_name` and `mlflow_run_name` in the
    global config, plus `mlflow_tracking_token` for servers that require authentication.

    Uses `MlflowClient` with an explicit run id rather than the fluent `mlflow.*` API, which
    tracks the active run in thread-local state that Gym's async call sites don't share.
    """

    name: ClassVar[str] = "mlflow"
    config_model: ClassVar[type[RunExportConfig]] = MLflowExportConfig

    CONFIG_ARTIFACT_FILE: ClassVar[str] = "global_config.json"
    # Where a reopened run records each later segment's config; the first segment's stays in CONFIG_ARTIFACT_FILE.
    SEGMENT_CONFIG_ARTIFACT_DIR: ClassVar[str] = "config"
    # Can't write .jsonl: `log_table` accepts only .json/.parquet, and writes one table document.
    ROLLOUTS_ARTIFACT_FILE: ClassVar[str] = "rollouts.json"
    RESUME_COUNT_TAG: ClassVar[str] = "gym_resume_count"
    # A run that selected its tasks by id (task_ids, task_ids_fpath): its score is a subset's, never the benchmark's.
    TASK_SELECTION_TAG: ClassVar[str] = "gym_task_selection"
    TASK_SELECTION_SOURCE_TAG: ClassVar[str] = "gym_task_selection_source"
    TASK_IDS_SHA256_TAG: ClassVar[str] = "gym_task_ids_sha256"
    # The tasksets the run's results record in `_ng_taskset`, sorted and joined with commas, so that other systems that
    # read MLflow runs can match a run by Gym's catalog names.
    TASKSET_TAG: ClassVar[str] = "nemo.gym.taskset"

    def __init__(self, global_config_dict: DictConfig) -> None:
        super().__init__(global_config_dict)
        self.config = MLFlowConfig.model_validate(global_config_dict)
        self.client: Optional[MlflowClient] = None
        self.run_id: Optional[str] = None
        # The reopened run's status and resume count before this job reopened it, restored by `start_over`.
        self._prior_status: Optional[str] = None
        self._prior_resumes: Optional[str] = None
        self._pending_operations: list[Any] = []
        self._live_finalized = False
        self._delivered_config_digest: bytes | None = None
        self._delivered_rollouts: Counter[bytes] = Counter()
        self._delivered_metrics: dict[str, Any] = {}

    def setup(self) -> None:
        if self._exported_artifacts is not None:
            config = OmegaConf.load(self._exported_artifacts.resolved_config_yaml_fpath)
        else:
            config = OmegaConf.create(
                hide_secrets_in_container(OmegaConf.to_container(self.global_config_dict, resolve=False))
            )
        _config_payload(config)
        # The MLflow SDK reads the bearer token from the environment, not from client kwargs.
        # Left unset for unauthenticated servers so no stray Authorization header is sent.
        if self.config.mlflow_tracking_token:
            environ["MLFLOW_TRACKING_TOKEN"] = self.config.mlflow_tracking_token
        self.client = MlflowClient(tracking_uri=self.config.mlflow_tracking_uri)
        experiment_id = self._experiment_id(self.config.mlflow_experiment_name)
        # create_run takes tags as a dict; mlflow.note.content is the key MLflow renders as the run description.
        tags = dict(self.config.mlflow_run_tags)
        if self.config.mlflow_run_description:
            tags["mlflow.note.content"] = self.config.mlflow_run_description
        # A resumed or resubmitted run reopens the MLflow run recorded next to its output, unless that run is gone.
        recorded = self._recorded_run_id()
        if recorded is not None and self._is_active(recorded):
            self.run_id = recorded
            run = self.client.get_run(self.run_id)
            self._prior_status = run.info.status
            self._prior_resumes = run.data.tags.get(self.RESUME_COUNT_TAG)
            self.client.update_run(self.run_id, status="RUNNING")
            # Counts the times this run was reopened, so a reader knows its metrics span several jobs.
            self.client.set_tag(self.run_id, self.RESUME_COUNT_TAG, str(int(self._prior_resumes or 0) + 1))
            self.reopened = True
            return
        if self._exported_artifacts is not None:
            # A post-run export tags the run with its tasksets as it creates it, whether or not it uploads the rollouts.
            tags.update(self._saved_taskset_tags(self._exported_artifacts.rollouts_jsonl_fpath))
        self.run_id = self.client.create_run(
            experiment_id, run_name=self.config.mlflow_run_name, tags=tags or None
        ).info.run_id
        self._record_run_id(self.run_id)

    def teardown(self) -> None:
        self._flush_pending_config()
        if self.client is not None and self.run_id is not None:
            self.client.set_terminated(
                self.run_id, status="FAILED" if run_failed() or self._delivery_failed else "FINISHED"
            )
        self.client = None
        self.run_id = None
        self.reopened = False

    def _close_reopened(self) -> None:
        # Leave the reopened run as the earlier job left it: no rollout or metric of this job reached it. Let go of
        # it first, so the new output never logs to it, even when this fails.
        client, run_id = self._active()
        self.client, self.run_id, self.reopened = None, None, False
        client.update_run(run_id, status=self._prior_status)
        if self._prior_resumes is None:
            client.delete_tag(run_id, self.RESUME_COUNT_TAG)
        else:
            client.set_tag(run_id, self.RESUME_COUNT_TAG, self._prior_resumes)

    def _is_active(self, run_id: str) -> bool:
        """Whether the recorded run still exists and is not deleted; a new run takes the place of one that is not."""
        try:
            return self.client.get_run(run_id).info.lifecycle_stage == "active"
        except MlflowException as e:
            if e.error_code == "RESOURCE_DOES_NOT_EXIST":
                return False
            raise

    def _experiment_id(self, name: str) -> str:
        experiment = self.client.get_experiment_by_name(name)
        if experiment is not None:
            return experiment.experiment_id
        try:
            return self.client.create_experiment(name)
        except MlflowException:
            # Lost a create race against a concurrent shard; the experiment now exists.
            return self.client.get_experiment_by_name(name).experiment_id

    def _active(self) -> tuple[MlflowClient, str]:
        if self.client is None or self.run_id is None:
            raise RuntimeError("MLflow run is not open; call setup() before logging.")
        return self.client, self.run_id

    def _batch_mode(self) -> dict[str, bool]:
        """`log_batch` arguments: a post-run export waits for each batch.

        With MLflow's async logging (``MLFLOW_ENABLE_ASYNC_LOGGING``) a batch call returns before the server has the
        batch. The post-run receipt says the whole run reached the backend, so the export logs synchronously and a
        failed batch raises before the receipt is written. A live run keeps MLflow's default.
        """
        return {"synchronous": True} if self._exported_artifacts is not None else {}

    def _log_config(self, config_dict: DictConfig) -> None:
        client, run_id = self._active()
        container = _config_payload(config_dict)

        params = [
            Param(name, str(value)[:MAX_PARAM_VAL_LENGTH])
            for key, value in _flatten_config(container)
            if (name := _sanitize_key(key)) is not None
        ]

        if self.reopened:
            # A later segment's config differs (e.g. the policy server's host and port), and MLflow refuses to
            # change a logged param. So the first segment's params and config artifact stay as they are, only new
            # keys become params, and the full config goes to a file of its own. Its name needs no read of the
            # run's artifacts: the start time orders segments, and the content digest keeps two segments that
            # start in the same second from overwriting each other.
            logged = client.get_run(run_id).data.params
            params = [param for param in params if param.key not in logged]
            digest = hashlib.sha256(json.dumps(container, sort_keys=True, default=str).encode()).hexdigest()[:12]
            started = strftime("%Y%m%dT%H%M%SZ", gmtime())
            client.log_dict(run_id, container, f"{self.SEGMENT_CONFIG_ARTIFACT_DIR}/segment_{started}_{digest}.json")
        else:
            # Log the whole config first: params are lossy (flat, truncated, length-capped), so the
            # artifact is the record of what actually ran.
            client.log_dict(run_id, container, self.CONFIG_ARTIFACT_FILE)

        for batch in batched(params, MAX_PARAMS_TAGS_PER_BATCH):
            self._retain_operation(client.log_batch(run_id, params=batch, **self._batch_mode()))
        subset_tags = [RunTag(key, value) for key, value in self._task_selection_tags(container).items()]
        if subset_tags:
            self._retain_operation(client.log_batch(run_id, tags=subset_tags, **self._batch_mode()))

        self._delivered_config_digest = self._payload_digest(container)

    def _task_selection_tags(self, container: Any) -> dict[str, str]:
        """The tags that mark a subset run: ``gym_task_selection=subset``, the list's source and the ids' sha256.

        A post-run export reads the record the run saved beside its rollouts; a live run reads its setting (the inline
        ids, or the id file it is about to run). A digest that cannot be read is ``unknown``: still a subset.
        """
        if not isinstance(container, dict):
            return {}
        task_ids, fpath = container.get("task_ids"), container.get("task_ids_fpath")
        if task_ids is None and not fpath:
            return {}
        source, digest = (fpath or "task_ids"), None
        if self._exported_artifacts is not None:
            record = read_task_selection_record(task_selection_path_for(self._exported_artifacts.rollouts_jsonl_fpath))
            if record is not None:
                source, digest = record.get("source") or source, record.get("task_ids_sha256")
        else:
            try:
                selection = task_selection(task_ids, fpath)
            except (ConfigError, OSError, ValueError, TypeError):
                selection = None
            if selection is not None:
                digest = task_ids_digest(selection.task_ids)
        return {
            self.TASK_SELECTION_TAG: "subset",
            self.TASK_SELECTION_SOURCE_TAG: str(source)[:MAX_PARAM_VAL_LENGTH],
            self.TASK_IDS_SHA256_TAG: digest if isinstance(digest, str) else "unknown",
        }

    def _taskset_tags(self, rows: Iterable[Mapping[str, Any]]) -> dict[str, str]:
        """``nemo.gym.taskset``: the distinct tasksets ``rows`` record, sorted and joined with commas.

        Empty when the rows record no taskset, and when ``mlflow_run_tags`` sets the tag itself, which is then kept as
        set and the rows are not read.
        """
        if self.TASKSET_TAG in self.config.mlflow_run_tags:
            return {}
        recorded = {row.get(TASKSET_STAMP_KEY_NAME) for row in rows}
        tasksets = sorted(taskset for taskset in recorded if isinstance(taskset, str) and taskset)
        return {self.TASKSET_TAG: _taskset_tag_value(tasksets)} if tasksets else {}

    def _saved_taskset_tags(self, rollouts_fpath: Path) -> dict[str, str]:
        """``_taskset_tags`` of a saved rollouts file that is read only for the tag.

        A file or line that cannot be read logs a warning and gives no tag, never a partial one: the tag must not fail
        an export or a run's completion. An export that uploads the rollouts reads them first, and fails on such a file.
        """
        try:
            return self._taskset_tags(_result_rows(rollouts_fpath))
        except (OSError, ValueError) as exc:
            logger.warning(
                f"Exporter {self.name} sets no {self.TASKSET_TAG} tag: {rollouts_fpath} cannot be read: {exc}"
            )
            return {}

    @staticmethod
    def _payload_digest(payload: Any) -> bytes:
        return hashlib.sha256(orjson.dumps(payload, option=orjson.OPT_SORT_KEYS)).digest()

    def _log_metrics(self, metrics: dict[str, Any], step: Optional[int] = None) -> None:
        client, run_id = self._active()
        timestamp = int(time() * 1000)

        # MLflow metrics must be numeric, so strings become tags rather than being lost and None is
        # dropped.
        numeric: list[Metric] = []
        tags: list[RunTag] = []
        for key, value in metrics.items():
            name = _sanitize_key(key)
            if name is None:
                continue
            if isinstance(value, bool) or isinstance(value, (int, float)):
                numeric.append(Metric(name, float(value), timestamp, step or 0))
            elif isinstance(value, str):
                tags.append(RunTag(name, value[:MAX_PARAM_VAL_LENGTH]))

        for batch in batched(numeric, MAX_METRICS_PER_BATCH):
            self._retain_operation(client.log_batch(run_id, metrics=batch, **self._batch_mode()))
        for batch in batched(tags, MAX_PARAMS_TAGS_PER_BATCH):
            self._retain_operation(client.log_batch(run_id, tags=batch, **self._batch_mode()))

        self._delivered_metrics.update({metric.key: metric.value for metric in numeric})
        self._delivered_metrics.update({tag.key: tag.value for tag in tags})

    def _log_rollouts(self, rollouts: list[dict[str, Any]]) -> None:
        client, run_id = self._active()
        # A live run is tagged with the tasksets of the rollouts it is handed, which on resume include the earlier
        # jobs' landed rollouts. A post-run export tagged its run when it created it.
        if self._exported_artifacts is None and (taskset := self._taskset_tags(rollouts)):
            tags = [RunTag(key, value) for key, value in taskset.items()]
            self._retain_operation(client.log_batch(run_id, tags=tags, **self._batch_mode()))
        if self.reopened:
            # A resumed run is handed every rollout that landed in its output, and `log_table` appends to the table
            # an earlier job logged: skip the landed rollouts that table holds. A failed or no-persist attempt in the
            # table does not count, so a rollout that lands on resume is logged next to it.
            landed = self._landed_rollout_keys(client, run_id)
            rollouts = [rollout for rollout in rollouts if not (_landed(rollout) and _rollout_key(rollout) in landed)]
            if not rollouts:
                return
        # One JSON blob per row, matching the W&B rollouts table: rollouts have no stable column
        # set across environments. `log_table` appends when the artifact already exists.
        rows = [orjson.dumps(rollout).decode() for rollout in rollouts]
        client.log_table(run_id, data={"Rollout": rows}, artifact_file=self.ROLLOUTS_ARTIFACT_FILE)
        # log_table uploads synchronously. Record only the exact serialized payload acknowledged by that call.
        self._delivered_rollouts.update(self._payload_digest(orjson.loads(row)) for row in rows)

    def _retain_operation(self, operation: Any) -> None:
        if operation is not None:
            self._pending_operations.append(operation)

    def link_superseding_export(self, live_run_id: str, run_id: str) -> None:
        """Tag the live run `superseded_by=<run_id>` and the post-run export's run `supersedes=<live_run_id>`.

        A reader that finds two runs for one evaluation picks the one the receipt names. Only tags are set, with this
        live activation's client: metrics, params and status are untouched, and MLflow accepts tags on a finished
        run. Each failure is logged and ignored; the receipt is already written.
        """
        if self.client is None:
            logger.warning(f"Exporter {self.name} could not tag runs {live_run_id} and {run_id}: no open client")
            return
        for target, key, value in ((live_run_id, "superseded_by", run_id), (run_id, "supersedes", live_run_id)):
            try:
                self.client.set_tag(target, key, value)
            except Exception as e:
                logger.warning(f"Exporter {self.name} could not tag run {target} {key}={value}: {e}")

    def finalize_live(self, artifacts: RunArtifacts, version: dict[str, str | None]) -> None:
        """Certify the same fresh live run only after the caller verifies final collection and health files."""
        if self._live_finalized or self.reopened or self._exported_artifacts is not None:
            return
        if self._delivery_failed or run_failed():
            raise RuntimeError("Live tracking delivery failed; no completion receipt was written.")
        upload = UploadRolloutsConfigMixin.model_validate(self.global_config_dict).upload_rollouts
        client, run_id = self._active()
        marker = artifacts.export_done_fpath(self.name)
        if marker.exists():
            raise RuntimeError("An existing completion receipt is never replaced by live finalization.")
        if _live_run_id(artifacts, self.name) != run_id or self._run_id_fpath() != artifacts.exporter_run_id_fpath(
            self.name
        ):
            raise RuntimeError("Live exporter activation does not own these run artifacts.")
        if version != _artifact_version(artifacts):
            raise RuntimeError("Run artifacts changed before live delivery verification.")
        try:
            for operation in self._pending_operations:
                operation.wait()
            self._pending_operations.clear()
            saved_config = OmegaConf.load(artifacts.resolved_config_yaml_fpath)
            if self._delivered_config_digest != self._payload_digest(_config_payload(saved_config)):
                raise RuntimeError("Delivered configuration differs from the final saved configuration.")
            if upload != _upload_intent(saved_config).upload_rollouts:
                raise RuntimeError("Live upload setting differs from the final saved configuration.")
            if upload:
                from nemo_gym.artifacts.rollout_rows import NG_DISPATCH_DRAINED_KEY, _rollout_for_export

                with artifacts.rollouts_jsonl_fpath.open("rb") as stream:
                    rows = (orjson.loads(line) for line in stream if line.strip())
                    expected = Counter(
                        self._payload_digest(_rollout_for_export(row))
                        for row in rows
                        if not row.get(NG_DISPATCH_DRAINED_KEY)
                    )
                if not expected or self._delivered_rollouts != expected:
                    raise RuntimeError("Acknowledged rollout payloads do not match the final saved output.")
            run = client.get_run(run_id)
            if run.info.run_id != run_id:
                raise RuntimeError("Tracking service returned a different run.")
            health_version = health_source_artifacts(artifacts, version)
            metrics = flatten_aggregate_metrics(
                orjson.loads(artifacts.aggregate_metrics_json_fpath.read_bytes()), source_artifacts=health_version
            )
            if not metrics:
                raise RuntimeError("Final aggregate has no delivery evidence.")
            for key, value in metrics.items():
                name = _sanitize_key(key)
                if name is None or value is None:
                    continue
                observed = self._delivered_metrics.get(name)
                expected_value = (
                    float(value) if isinstance(value, (bool, int, float)) else str(value)[:MAX_PARAM_VAL_LENGTH]
                )
                if observed != expected_value:
                    raise RuntimeError("Delivered aggregate metrics differ from the final saved aggregate.")
            if not upload and (taskset := self._saved_taskset_tags(artifacts.rollouts_jsonl_fpath)):
                # The rollouts never reached `_log_rollouts`, which tags a live run: tag it from the saved ones.
                tags = [RunTag(key, value) for key, value in taskset.items()]
                client.log_batch(run_id, tags=tags, synchronous=True)
            client.set_terminated(run_id, status="FINISHED")
            finished = client.get_run(run_id)
            if finished.info.run_id != run_id or finished.info.status != "FINISHED":
                raise RuntimeError("Tracking service did not confirm the same run finished.")
            if (
                version != _artifact_version(artifacts)
                or health_source_artifacts(artifacts, version) != health_version
            ):
                raise RuntimeError("Run artifacts changed during live delivery verification.")
            _write_marker_atomically(
                marker,
                orjson.dumps(
                    {
                        "version": 1,
                        "run_id": run_id,
                        "artifacts": version,
                        "uploaded_rollouts": upload,
                        "rollout_projection_version": 1,
                    }
                ).decode(),
            )
            self._live_finalized = True
        except Exception:
            self._delivery_failed = True
            raise

    def _landed_rollout_keys(self, client: MlflowClient, run_id: str) -> set[tuple[Any, Any]]:
        # Read from this run, as `log_table` does when it appends: `load_table` searches the fluent API's global
        # tracking URI, not this client's.
        if self.ROLLOUTS_ARTIFACT_FILE not in {artifact.path for artifact in client.list_artifacts(run_id)}:
            return set()
        with tempfile.TemporaryDirectory() as tmpdir:
            table = json.loads(
                Path(client.download_artifacts(run_id, self.ROLLOUTS_ARTIFACT_FILE, tmpdir)).read_text()
            )
        column = table["columns"].index("Rollout")
        rollouts = (orjson.loads(row[column]) for row in table["data"])
        return {_rollout_key(rollout) for rollout in rollouts if _landed(rollout)}


# Ends a taskset list cut short to fit in an MLflow tag value.
_ELIDED_TASKSETS = "..."


def _taskset_tag_value(tasksets: list[str]) -> str:
    """The tasksets joined with commas. A list too long for an MLflow tag value keeps the whole names that fit and ends
    with ``...``, so that no name is cut short and a reader can tell the list is incomplete."""
    value = ",".join(tasksets)
    if len(value) <= MAX_TAG_VAL_LENGTH:
        return value
    room, kept = MAX_TAG_VAL_LENGTH - len(_ELIDED_TASKSETS), []
    for taskset in tasksets:
        room -= len(taskset) + len(",")
        if room < 0:
            break
        kept.append(taskset)
    logger.warning(
        f"The MLflow tag {MLflowExporter.TASKSET_TAG} names {len(kept)} of the run's {len(tasksets)} tasksets: "
        "the whole list does not fit in a tag value."
    )
    return ",".join([*kept, _ELIDED_TASKSETS])


def _result_rows(rollouts_fpath: Path) -> Iterable[dict[str, Any]]:
    """The rows of a saved rollouts file that a live run uploads, read one at a time. No rows when the file is gone, as
    it may be for a post-run export that does not upload the rollouts."""
    # Imported here: rollout collection imports the exporters.
    from nemo_gym.artifacts.rollout_rows import NG_DISPATCH_DRAINED_KEY

    if not rollouts_fpath.is_file():
        return
    with rollouts_fpath.open("rb") as stream:
        for line in stream:
            if line.strip():
                row = orjson.loads(line)
                if isinstance(row, dict) and not row.get(NG_DISPATCH_DRAINED_KEY):
                    yield row


def _rollout_key(rollout: dict[str, Any]) -> tuple[Any, Any]:
    return rollout.get(TASK_INDEX_KEY_NAME), rollout.get(ROLLOUT_INDEX_KEY_NAME)


def _landed(rollout: dict[str, Any]) -> bool:
    """Whether the rollout landed in the output: a failed attempt carries its failure class, and a no-persist one is
    written nowhere."""
    # Imported here: rollout collection imports the exporters.
    from nemo_gym.artifacts.rollout_rows import NG_FAILURE_CLASS_KEY, NG_NO_PERSIST_KEY

    return rollout.get(NG_FAILURE_CLASS_KEY) is None and not rollout.get(NG_NO_PERSIST_KEY)
