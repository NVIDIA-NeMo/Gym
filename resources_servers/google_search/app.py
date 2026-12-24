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
import json
import logging
import re
from typing import Optional

import requests
import trafilatura
from fastapi import FastAPI
from pydantic import BaseModel

from nemo_gym.server_runtime import (
    BaseResourcesServerConfig,
    BaseRunRequest,
    BaseVerifyRequest,
    BaseVerifyResponse,
    SimpleResourcesServer,
)
from nemo_gym.utils import is_nemo_gym_fastapi_entrypoint


logger = logging.getLogger(__name__)


class GoogleSearchResourcesServerConfig(BaseResourcesServerConfig):
    google_api_key: str
    google_cx: str


class BaseSearchQueryRequest(BaseModel):
    query: str


class BaseGetPageContentRequest(BaseModel):
    url: str


class BaseGetPageContentResponse(BaseModel):
    page_content: str


class BaseGetSearchQueryResponse(BaseModel):
    search_results: str


class GoogleSearchRunRequest(BaseRunRequest):
    expected_answer: str
    task_difficulty_qwen3_32b_avg_8: float


class GoogleSearchVerifyRequest(GoogleSearchRunRequest, BaseVerifyRequest):
    pass


class GoogleSearchVerifyResponse(BaseVerifyResponse):
    parsed_option: Optional[str] = None


def box_parser(output_str: str) -> Optional[str]:
    if not isinstance(output_str, str):
        output_str = str(output_str)

    if output_str is None:
        return None
    try:
        # The last box is the final answer: an earlier one may be a draft the model corrected
        matches = re.findall(r"\\boxed\{(.*?)\}", output_str)
        parsed_option = matches[-1].strip() if matches else None
        return parsed_option
    except Exception as e:
        print(f"Regex error: {e}")
        return None


def _extract_last_assistant_text(body: GoogleSearchVerifyRequest) -> str:
    last_message = body.response.output[-1]
    if last_message.type == "message" and last_message.role == "assistant":
        return last_message.content
    else:
        return None


class GoogleSearchResourcesServer(SimpleResourcesServer):
    config: GoogleSearchResourcesServerConfig

    def setup_webserver(self) -> FastAPI:
        app = super().setup_webserver()

        # Additional server routes go here! e.g.:
        # app.post("/get_weather")(self.get_weather)
        app.post("/search")(self.search)
        app.post("/browse")(self.browse)
        return app

    async def search(self, body: BaseSearchQueryRequest) -> BaseGetSearchQueryResponse:
        # The API key goes in a header instead of the `key=` query parameter.
        # HTTP client exceptions and debug logs quote the request URL verbatim, so a key there would leak with it.
        request_params = {
            "cx": self.config.google_cx,
            "q": body.query,
        }
        try:
            response = requests.get(
                "https://www.googleapis.com/customsearch/v1",
                params=request_params,
                headers={"X-goog-api-key": self.config.google_api_key},
                timeout=10,
            )
            response.raise_for_status()
            json_str = json.dumps(response.json())
            return BaseGetSearchQueryResponse(search_results=json_str)
        except Exception as e:
            # The tool result goes to the model and is saved in rollout files, so it names only the kind of failure.
            # The exception text can quote request details, so it goes only to the server log.
            logger.warning("Google search request failed: %r", e)
            status_code = getattr(getattr(e, "response", None), "status_code", None)
            if status_code is not None:
                return BaseGetSearchQueryResponse(
                    search_results=f"Error: search request failed with HTTP {status_code}"
                )
            return BaseGetSearchQueryResponse(search_results=f"Error: search request failed ({type(e).__name__})")

    async def browse(self, body: BaseGetPageContentRequest) -> BaseGetPageContentResponse:
        try:
            html = trafilatura.fetch_url(body.url)
            if html:
                text = trafilatura.extract(html)
                if len(text.split()) > 10000:
                    text = text[:5000] + "..." + text[-5000:]
                if text:
                    return BaseGetPageContentResponse(page_content=text)
                else:
                    return BaseGetPageContentResponse(page_content="No text found")
            else:
                return BaseGetPageContentResponse(page_content="No HTML found")
        except Exception as e:
            return BaseGetPageContentResponse(page_content=f"Error: Unexpected error = {str(e)}")

    async def verify(self, body: GoogleSearchVerifyRequest) -> GoogleSearchVerifyResponse:
        expected_answer = body.expected_answer
        response_text = _extract_last_assistant_text(body)
        parsed_option = box_parser(response_text)
        if parsed_option == expected_answer:
            reward = 1.0
        else:
            reward = 0.0
        return GoogleSearchVerifyResponse(**body.model_dump(), reward=reward, parsed_option=parsed_option)


if __name__ == "__main__":
    GoogleSearchResourcesServer.run_webserver()
elif is_nemo_gym_fastapi_entrypoint(__file__):
    # With num_workers > 1, uvicorn imports this module in each worker and serves its module-level `app`.
    app = GoogleSearchResourcesServer.run_webserver()  # noqa: F401
