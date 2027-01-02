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
from typing import Any, Dict, List, Literal

# Pre-import packages that nltk pulls in during its init so they are already in
# sys.modules before nltk's inisec.py finder is installed. nltk>=3.9 blocks any
# import originating from nltk if the module path falls inside the process CWD —
# which happens in CI where the server venv lives inside the repo root.
import defusedxml.ElementTree  # noqa: F401
import regex  # noqa: F401
from fastapi import FastAPI
from pydantic import model_validator
from verifiable_instructions import instructions_registry

from nemo_gym.server_runtime import (
    BaseResourcesServerConfig,
    BaseRunRequest,
    BaseVerifyRequest,
    BaseVerifyResponse,
    SimpleResourcesServer,
)
from nemo_gym.utils import is_nemo_gym_fastapi_entrypoint
from resources_servers.instruction_following.count_unique import CountUniqueChecker
from resources_servers.instruction_following.counting_composition import CountingCompositionChecker
from resources_servers.instruction_following.indicifeval import (
    IndicIFEvalMetadata,
    IndicIFEvalScores,
    aggregate_scores,
    score_response,
)
from resources_servers.instruction_following.keyword_counts import (
    CountIncrementWordChecker,
    KeywordFrequencyChecker,
    KeywordFrequencyCheckerDifferent,
)


# The upstream count:counting_composition and count:count_unique checkers count punctuation tokens as
# words, so responses that follow their instruction fail (https://github.com/NVIDIA-NeMo/Gym/issues/4613,
# https://github.com/NVIDIA-NeMo/Gym/issues/5067). The local keyword counters
# also require whole-word matches.
INSTRUCTION_DICT = {
    **instructions_registry.INSTRUCTION_DICT,
    "count:count_increment_word": CountIncrementWordChecker,
    "keywords:frequency": KeywordFrequencyChecker,
    "keywords:word_count_different_numbers": KeywordFrequencyCheckerDifferent,
    "count:counting_composition": CountingCompositionChecker,
    "count:count_unique": CountUniqueChecker,
}


class InstructionFollowingResourcesServerConfig(BaseResourcesServerConfig):
    instruction_backend: Literal["english", "indicifeval_trans"] = "english"


class InstructionFollowingRunRequest(BaseRunRequest):
    id: int
    verifier_metadata: Dict[str, Any] = {}

    @model_validator(mode="before")
    @classmethod
    def _migrate_legacy_metadata(cls, data: Any) -> Any:
        """Backward compatibility for rows that store verifier fields at the top level.

        Older datasets (e.g. blends already published to HuggingFace) keep
        instruction_id_list/prompt/kwargs/grading_mode at the top level rather than under
        verifier_metadata. Copy any such field into verifier_metadata when it isn't already
        present there, so both the legacy and the current format verify without re-preprocessing.
        Explicit verifier_metadata values take precedence over top-level ones.
        """
        if not isinstance(data, dict):
            return data
        data = dict(data)
        metadata = dict(data.get("verifier_metadata") or {})
        for field in ("instruction_id_list", "prompt", "kwargs", "grading_mode"):
            if field not in metadata and field in data:
                metadata[field] = data[field]
        data["verifier_metadata"] = metadata
        return data

    @model_validator(mode="after")
    def _validate_verifier_metadata(self) -> "InstructionFollowingRunRequest":
        missing = [f for f in ("instruction_id_list", "prompt", "kwargs") if f not in self.verifier_metadata]
        if missing:
            raise ValueError(f"verifier_metadata is missing required fields: {missing}")
        return self


class InstructionFollowingVerifyRequest(InstructionFollowingRunRequest, BaseVerifyRequest):
    pass


class InstructionFollowingVerifyResponse(BaseVerifyResponse):
    follow_all_instructions: bool
    follow_instruction_list: List[bool]
    verifier_metadata: Dict[str, Any]


class IndicIFEvalVerifyResponse(InstructionFollowingVerifyResponse, IndicIFEvalScores):
    """English IFEval's wire format plus the four upstream IndicIFEval metrics."""


class InstructionFollowingResourcesServer(SimpleResourcesServer):
    # Each verification checks the response against the task's instructions: there is no session state to export,
    # and a checkpoint can re-run a verification after a crash instead of waiting for it.
    checkpoint_mode = "stateless"
    checkpoint_verify = "replay"
    config: InstructionFollowingResourcesServerConfig

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._ensure_nltk_data()
        if self.config.instruction_backend == "indicifeval_trans":
            from resources_servers.instruction_following.setup_indicifeval import load_harness

            load_harness()

    def _ensure_nltk_data(self):
        """Ensure required NLTK data is available at startup.

        nltk.download() always fetches the remote package index even when the
        data is already present. Guard with a local find() first to skip the
        download when the data already exists.
        """
        try:
            import nltk

            try:
                nltk.data.find("tokenizers/punkt_tab")
            except LookupError:
                nltk.download("punkt_tab", quiet=True)
        except ImportError:
            # ifbench not available, skip
            pass
        except Exception as e:
            print(f"NLTK setup warning: {e}")

    def setup_webserver(self) -> FastAPI:
        app = super().setup_webserver()

        return app

    async def verify(
        self, body: InstructionFollowingVerifyRequest
    ) -> IndicIFEvalVerifyResponse | InstructionFollowingVerifyResponse:
        if self.config.instruction_backend == "indicifeval_trans":
            metadata = IndicIFEvalMetadata.model_validate(body.verifier_metadata)
            text = ""
            for item in reversed(body.response.output or []):
                if getattr(item, "type", None) == "message" and getattr(item, "role", None) == "assistant":
                    text = "".join(part.text for part in item.content if getattr(part, "type", None) == "output_text")
                    break
            scores = score_response(metadata, text)
            reward = float(scores.prompt_level_strict_acc)
            if metadata.grading_mode == "fraction":
                reward = sum(scores.inst_level_strict_acc) / len(scores.inst_level_strict_acc)
            return IndicIFEvalVerifyResponse(
                **body.model_dump(),
                **scores.model_dump(),
                reward=reward,
                follow_all_instructions=scores.prompt_level_strict_acc,
                follow_instruction_list=scores.inst_level_strict_acc,
            )

        # Get the final text response from the last output item
        final_response_text = ""
        if body.response.output:
            last_output = body.response.output[-1]
            if hasattr(last_output, "content") and last_output.content:
                # Extract text from the nested content structure
                final_response_text = last_output.content[0].text

        vm = body.verifier_metadata
        instruction_list = vm["instruction_id_list"]
        kwargs_list = vm["kwargs"]
        grading_mode = vm.get("grading_mode", "binary")
        is_following_list = []

        for instruction_id, kwargs in zip(instruction_list, kwargs_list):
            try:
                # Create instruction instance
                instruction_cls = INSTRUCTION_DICT[instruction_id]
                instruction = instruction_cls(instruction_id)

                # Handle None kwargs
                if kwargs is None:
                    kwargs = {}

                # Filter out None values from kwargs
                filtered_kwargs = {k: v for k, v in kwargs.items() if v is not None}

                # Build the instruction description with the provided kwargs
                instruction.build_description(**filtered_kwargs)

                # Check if the response follows the instruction
                if instruction.check_following(final_response_text):
                    is_following_list.append(True)
                else:
                    is_following_list.append(False)

            except Exception as e:
                # If there's an error processing the instruction, mark as failed
                print(f"Error processing instruction {instruction_id}: {e}")
                is_following_list.append(False)

        # Calculate overall success
        if grading_mode == "binary":
            reward = float(all(is_following_list))
        elif grading_mode == "fraction":
            reward = float((sum(is_following_list) / len(is_following_list)) if is_following_list else 0.0)
        else:
            raise ValueError(f"Invalid grading_mode: {grading_mode}")

        return InstructionFollowingVerifyResponse(
            **body.model_dump(),
            reward=float(reward),
            follow_all_instructions=all(is_following_list),
            follow_instruction_list=is_following_list,
        )

    def compute_metrics(self, tasks: List[List[Dict[str, Any]]]) -> Dict[str, Any]:
        if self.config.instruction_backend == "indicifeval_trans":
            return aggregate_scores(tasks)
        return super().compute_metrics(tasks)

    def get_key_metrics(self, agent_metrics: Dict[str, Any]) -> Dict[str, Any]:
        """Expose the four Indic accuracies, including instruction micro-averages."""
        if self.config.instruction_backend == "indicifeval_trans":
            keys = (
                "prompt_level_strict_acc",
                "inst_level_strict_acc",
                "prompt_level_loose_acc",
                "inst_level_loose_acc",
            )
            return {key: agent_metrics[key] for key in keys if key in agent_metrics}
        return super().get_key_metrics(agent_metrics)


if __name__ == "__main__":
    InstructionFollowingResourcesServer.run_webserver()
elif is_nemo_gym_fastapi_entrypoint(__file__):
    # With num_workers > 1, uvicorn imports this module in each worker and serves its module-level `app`.
    app = InstructionFollowingResourcesServer.run_webserver()  # noqa: F401
