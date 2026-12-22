# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
from io import BytesIO
from unittest.mock import MagicMock, patch
from zipfile import ZipFile

import pytest
from omegaconf import OmegaConf

from benchmarks.aalcr import prepare as v1_0
from benchmarks.aalcr import prepare_v1_1 as v1_1
from nemo_gym.data import TrainDataProcessor
from nemo_gym.data.dataset_preparation import TrainDataProcessorConfig


ROW = {
    "document_category": "category",
    "document_set_id": "set",
    "question_id": 28,
    "question": "What percentage?",
    "answer": "65.8%",
    "data_source_filenames": "document.txt",
    "data_source_urls": "https://example.com/document",
    "input_tokens": 90000,
}


def _documents_zip() -> bytes:
    payload = BytesIO()
    with ZipFile(payload, "w") as archive:
        archive.writestr("lcr/category/set/document.txt", "document contents")
    return payload.getvalue()


@pytest.mark.parametrize("module", [v1_0, v1_1], ids=["v1.0", "v1.1"])
def test_prepare_and_strictly_collate_current_and_historical_rows(module, tmp_path) -> None:
    output_fpath = tmp_path / module.OUTPUT_FPATH.name
    response = MagicMock(content=_documents_zip())

    with (
        patch.object(v1_0, "load_dataset", return_value=[ROW]) as load_dataset,
        patch.object(v1_0, "get_hf_token", return_value="token"),
        patch.object(v1_0.requests, "get", return_value=response) as get,
        patch.object(module, "OUTPUT_FPATH", output_fpath),
    ):
        result = module.prepare(dataset_revision=module.DATASET_REVISION)

    assert result == output_fpath
    load_dataset.assert_called_once_with(
        "ArtificialAnalysis/AA-LCR",
        revision=module.DATASET_REVISION,
        split="test",
        token="token",
    )
    requested_url = get.call_args.args[0]
    assert f"/resolve/{module.DATASET_REVISION}/" in requested_url
    response.raise_for_status.assert_called_once_with()

    prompt = """BEGIN INPUT DOCUMENTS

BEGIN DOCUMENT 1:
document contents
END DOCUMENT 1

END INPUT DOCUMENTS

Answer the following question using the input documents provided above.

START QUESTION

What percentage?

END QUESTION
"""
    prepared_row = json.loads(output_fpath.read_text())
    assert prepared_row == {
        "responses_create_params": {"input": [{"role": "user", "content": prompt}]},
        "task_id": "28",
        **ROW,
        "input_tokens_band": "80k-100k",
        "aa_lcr_version": module.BENCHMARK_VERSION,
        "aa_lcr_dataset_revision": module.DATASET_REVISION,
        "aa_lcr_judge_protocol": module.JUDGE_PROTOCOL,
    }

    # Older prepared rows have the same schema except for the task ID.
    historical_row = prepared_row.copy()
    del historical_row["task_id"]
    with output_fpath.open("a") as rows:
        rows.write(json.dumps(historical_row) + "\n")

    config_name = "config.yaml" if module is v1_0 else "config_v1_1.yaml"
    config = OmegaConf.load(v1_0.BENCHMARK_DIR / config_name)
    processor = TrainDataProcessor()
    settings = TrainDataProcessorConfig(output_dirpath=str(tmp_path), mode="train_preparation")
    instances = processor.load_and_validate_server_instance_configs(settings, config)
    dataset = instances[0].datasets[0]
    dataset.jsonl_fpath = str(output_fpath)
    dataset.num_repeats = 1
    paths = processor._collate_samples_single_type(
        "benchmark", instances, output_dir=tmp_path / "collated", task_data_validation="error"
    )
    assert sum(len(path.read_text().splitlines()) for path in paths) == 2


@pytest.mark.parametrize("module", [v1_0, v1_1], ids=["v1.0", "v1.1"])
def test_prepare_rejects_a_different_dataset_revision(module) -> None:
    with pytest.raises(ValueError, match="requires dataset revision"):
        module.prepare(dataset_revision="0" * 40)
