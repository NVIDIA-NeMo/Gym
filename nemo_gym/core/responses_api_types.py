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
from collections.abc import Mapping
from typing import (
    Annotated,
    Any,
    Dict,
    List,
    Literal,
    NotRequired,
    Optional,
    Required,
    TypeAlias,
    Union,
    get_args,
)
from urllib.parse import urlsplit

from openai.types.chat import (
    ChatCompletion,
    ChatCompletionAllowedToolChoiceParam,
    ChatCompletionAllowedToolsParam,
    ChatCompletionAssistantMessageParam,
    ChatCompletionContentPartImageParam,
    ChatCompletionContentPartTextParam,
    ChatCompletionDeveloperMessageParam,
    ChatCompletionMessage,
    ChatCompletionMessageToolCall,
    ChatCompletionMessageToolCallParam,
    ChatCompletionNamedToolChoiceCustomParam,
    ChatCompletionNamedToolChoiceParam,
    ChatCompletionPredictionContentParam,
    ChatCompletionSystemMessageParam,
    ChatCompletionToolMessageParam,
    ChatCompletionToolParam,
    ChatCompletionUserMessageParam,
)
from openai.types.chat.chat_completion import Choice
from openai.types.chat.chat_completion_assistant_message_param import (
    ContentArrayOfContentPart,
)
from openai.types.chat.chat_completion_content_part_param import File as ChatCompletionContentPartFileParam
from openai.types.chat.chat_completion_custom_tool_param import ChatCompletionCustomToolParam
from openai.types.chat.chat_completion_message_custom_tool_call import ChatCompletionMessageCustomToolCall
from openai.types.chat.chat_completion_message_custom_tool_call_param import ChatCompletionMessageCustomToolCallParam
from openai.types.chat.completion_create_params import (
    ChatCompletionAudioParam,
    ChatCompletionStreamOptionsParam,
    ReasoningEffort,
    ResponseFormat,
    WebSearchOptions,
)
from openai.types.chat.completion_create_params import (
    PromptCacheOptions as ChatPromptCacheOptions,
)
from openai.types.responses import (
    ApplyPatchToolParam,
    ComputerToolParam,
    ComputerUsePreviewToolParam,
    ContainerAutoParam,
    ContainerNetworkPolicyAllowlistParam,
    ContainerNetworkPolicyDisabledParam,
    ContainerNetworkPolicyDomainSecretParam,
    ContainerReferenceParam,
    CustomToolParam,
    FileSearchToolParam,
    FunctionShellToolParam,
    FunctionToolParam,
    InlineSkillParam,
    LocalEnvironmentParam,
    LocalSkillParam,
    NamespaceToolParam,
    Response,
    ResponseApplyPatchToolCall,
    ResponseApplyPatchToolCallOutput,
    ResponseCodeInterpreterToolCall,
    ResponseCompactionItem,
    ResponseComputerToolCall,
    ResponseComputerToolCallOutputItem,
    ResponseCustomToolCall,
    ResponseCustomToolCallOutputItem,
    ResponseFileSearchToolCall,
    ResponseFunctionShellToolCall,
    ResponseFunctionShellToolCallOutput,
    ResponseFunctionToolCallOutputItem,
    ResponseFunctionWebSearch,
    ResponseInputTextParam,
    ResponseToolSearchCall,
    ResponseToolSearchOutputItem,
    SkillReferenceParam,
    ToolChoiceAllowedParam,
    ToolChoiceApplyPatchParam,
    ToolChoiceCustomParam,
    ToolChoiceFunctionParam,
    ToolChoiceMcpParam,
    ToolChoiceOptions,
    ToolChoiceShellParam,
    ToolChoiceTypesParam,
    ToolSearchToolParam,
    WebSearchPreviewToolParam,
    WebSearchToolParam,
)
from openai.types.responses.namespace_tool_param import Tool as NamespaceToolParamTool
from openai.types.responses.response_conversation_param_param import ResponseConversationParamParam
from openai.types.responses.response_create_params import (
    ContextManagement,
    Metadata,
    Moderation,
    Reasoning,
    ResponseIncludable,
    ResponsePromptParam,
    ResponsesModel,
    ResponseTextConfigParam,
    StreamOptions,
    ToolChoiceSpecificProgrammaticToolCallingParam,
)
from openai.types.responses.response_create_params import PromptCacheOptions as ResponsesPromptCacheOptions
from openai.types.responses.response_function_call_output_item_list_param import (
    ResponseFunctionCallOutputItemListParam as ResponseFunctionCallOutputItemListParam,
)
from openai.types.responses.response_function_call_output_item_list_param import (
    ResponseFunctionCallOutputItemParam,
)
from openai.types.responses.response_function_tool_call import Caller as FunctionToolCallCaller
from openai.types.responses.response_function_tool_call_output_item import OutputOutputContentList
from openai.types.responses.response_function_web_search import ActionFind, ActionOpenPage, ActionSearch
from openai.types.responses.response_input_content_param import ResponseInputContentParam
from openai.types.responses.response_input_item import (
    AdditionalTools as InputAdditionalTools,
)
from openai.types.responses.response_input_item import (
    CompactionTrigger,
    ComputerCallOutput,
    LocalShellCallOutput,
    McpApprovalResponse,
    ResponseCustomToolCallOutput,
)
from openai.types.responses.response_input_param import FunctionCallOutputCaller
from openai.types.responses.response_output_item import (
    AdditionalTools as OutputAdditionalTools,
)
from openai.types.responses.response_output_item import (
    ImageGenerationCall,
    LocalShellCall,
    McpApprovalRequest,
    McpCall,
    McpListTools,
    Program,
    ProgramOutput,
)
from openai.types.responses.response_output_item import (
    LocalShellCallOutput as OutputLocalShellCallOutput,
)
from openai.types.responses.response_output_item import (
    McpApprovalResponse as OutputMcpApprovalResponse,
)
from openai.types.responses.response_output_text_param import Annotation
from openai.types.responses.response_reasoning_item import (
    Content as ReasoningContent,
)
from openai.types.responses.response_reasoning_item import (
    Summary,
)
from openai.types.responses.response_usage import InputTokensDetails as ResponseInputTokensDetails
from openai.types.responses.response_usage import OutputTokensDetails as ResponseOutputTokensDetails
from openai.types.responses.response_usage import ResponseUsage
from openai.types.responses.tool_param import (
    CodeInterpreter,
    CodeInterpreterContainerCodeInterpreterToolAuto,
    ImageGeneration,
    LocalShell,
    Mcp,
    ProgrammaticToolCalling,
)
from openai.types.shared.chat_model import ChatModel
from openai.types.shared_params import ComparisonFilter, CompoundFilter, FunctionDefinition
from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Discriminator,
    Field,
    JsonValue,
    Tag,
    field_serializer,
    field_validator,
    model_serializer,
    model_validator,
)
from typing_extensions import TypedDict


class ChatCompletionModeration(TypedDict, total=False):
    """Chat moderation shape omitted by some OpenAI SDK artifacts."""

    model: Required[str]


########################################
# Training-specific
########################################

# Per-token routed expert indices with shape [tokens, num_moe_layers, topk], either as
# nested int lists or as an opaque string envelope produced by the training framework
# (e.g. NeMo-RL's "nrlre1:<dtype>:<SxLxK>:<base64>"). Gym never inspects the value; the
# string form keeps multi-MB payloads cheap to validate and re-serialize at every hop.
RoutedExperts: TypeAlias = Union[str, List[List[List[int]]]]


class TokenIDLogProbMixin(BaseModel):
    prompt_token_ids: List[int]
    generation_token_ids: List[int]
    generation_log_probs: List[float]
    routed_experts: Optional[RoutedExperts] = None


class TokenIDLogProbTypedDictMixin(TypedDict):
    prompt_token_ids: List[int]
    generation_token_ids: List[int]
    generation_log_probs: List[float]
    routed_experts: NotRequired[RoutedExperts]


REQUIRED_TOKEN_METADATA_FIELDS = frozenset(
    {
        "prompt_token_ids",
        "generation_token_ids",
        "generation_log_probs",
    }
)
TOKEN_METADATA_FIELDS = REQUIRED_TOKEN_METADATA_FIELDS | {"routed_experts"}


def _validate_atomic_token_metadata(value: Any) -> Any:
    """Require complete token metadata when any token field is present."""
    if not isinstance(value, dict):
        return value

    present_fields = TOKEN_METADATA_FIELDS.intersection(value)
    if not present_fields:
        return value

    missing_fields = REQUIRED_TOKEN_METADATA_FIELDS.difference(present_fields)
    if missing_fields:
        missing = ", ".join(sorted(missing_fields))
        raise ValueError(f"Token metadata must include all required fields; missing: {missing}")

    TokenIDLogProbMixin.model_validate({field: value[field] for field in present_fields})
    return value


########################################
# Responses API inputs
########################################


class NeMoGymSummary(Summary):
    pass


class NeMoGymResponseReasoningItem(BaseModel):
    id: str
    # Override the Iterable to avoid lazy iterators in Pydantic validation.
    summary: List[NeMoGymSummary]
    type: Literal["reasoning"] = "reasoning"
    encrypted_content: Optional[str] = None
    content: Optional[List[ReasoningContent]] = None

    # As of Wed Sep 17, 2025, the OpenAI API with GPT-5 returns None for this status rather than a valid value here.
    # On subsequent calls to the OpenAI endpoints within a rollout, the status parameter is not accepted i.e. the OpenAI API returns a bad request when the status parameter is populated.
    # It's not clear whether or not this is intended. We comment out this status parameter here as a quick stop-gap to fix this issue in Gym re-queries.
    # status: Optional[Literal["in_progress", "completed", "incomplete"]] = None


class NeMoGymResponseReasoningInputItem(NeMoGymResponseReasoningItem):
    """A reasoning item replayed as request input without its id, as the Codex CLI sends it.

    Providers bind ``encrypted_content`` to the id of the item that produced it and reject a replay
    under any other id, so a missing id must stay missing rather than be filled in.
    """

    id: Optional[str] = None

    @model_serializer(mode="wrap")
    def _serialize_without_inventing_id(self, handler: Any) -> dict[str, Any]:
        # A full dump must not write ``"id": null``: that dict selects the id-requiring reasoning model.
        payload = handler(self)
        if "id" not in self.model_fields_set:
            payload.pop("id", None)
        return payload


class NeMoGymLogprobTopLogprob(TypedDict, total=False):
    """Copy of openai.types.responses.response_output_text_param.LogprobTopLogprob with List in place of Iterable."""

    token: Required[str]
    bytes: Required[List[int]]
    logprob: Required[float]


class NeMoGymLogprob(TypedDict, total=False):
    """Copy of openai.types.responses.response_output_text_param.Logprob with List in place of Iterable.

    Pydantic validates an Iterable field into a lazy iterator that can be read only once.
    The model server fills these logprobs, and the agent sends the output message back as input on the next turn.
    With the lazy form, orjson cannot encode that next request, and a second serialization returns empty lists.
    """

    token: Required[str]
    bytes: Required[List[int]]
    logprob: Required[float]
    top_logprobs: Required[List[NeMoGymLogprobTopLogprob]]


class NeMoGymResponseOutputText(BaseModel):
    # Override the Iterable to avoid lazy iterators in Pydantic validation.
    # The default is the empty list because a client that replays an output message it received
    # may omit `annotations` (the Responses API accepts that on input, and the Codex CLI does it).
    # Gym still emits `[]` on output.
    annotations: List[Annotation] = Field(default_factory=list)
    text: str
    type: Literal["output_text"] = "output_text"
    logprobs: Optional[List[NeMoGymLogprob]] = None


class NeMoGymResponseOutputRefusal(BaseModel):
    refusal: str
    type: Literal["refusal"] = "refusal"


NeMoGymContent: TypeAlias = Union[NeMoGymResponseOutputText, NeMoGymResponseOutputRefusal]


class NeMoGymResponseOutputMessage(BaseModel):
    id: str
    # Override the Iterable to avoid lazy iterators in Pydantic validation.
    content: List[NeMoGymContent]
    role: Literal["assistant"] = "assistant"
    status: Literal["in_progress", "completed", "incomplete"] = "completed"
    type: Literal["message"] = "message"
    # Preserve the response phase when replaying the item.
    phase: Optional[Literal["commentary", "final_answer"]] = None


class NeMoGymInputVideoPart(TypedDict, total=False):
    """Video content accepted by the Responses-compatible Gym API."""

    type: Required[Literal["input_video"]]
    video_url: Union[str, Dict[str, Any]]
    video: Union[str, Dict[str, Any]]


def _validate_input_video_part(value: Any) -> Any:
    """Require one non-empty source without changing the TypedDict representation."""

    if not isinstance(value, dict) or value.get("type") != "input_video":
        return value

    source_keys = [key for key in ("video_url", "video") if key in value]
    if len(source_keys) != 1:
        raise ValueError("input_video requires exactly one of video_url or video")

    source = value[source_keys[0]]
    url = source.get("url") if isinstance(source, dict) else source
    if not isinstance(url, str) or not url.strip():
        raise ValueError(f"input_video.{source_keys[0]} must contain a non-empty URL")
    return value


NeMoGymResponseInputContentPart: TypeAlias = Annotated[
    Union[ResponseInputContentParam, NeMoGymInputVideoPart],
    BeforeValidator(_validate_input_video_part),
]
NeMoGymResponseInputContentList: TypeAlias = List[NeMoGymResponseInputContentPart]


def _tool_video_source(source: object) -> str:
    url = source.get("url") if isinstance(source, dict) else source
    if not isinstance(url, str) or not url.strip():
        raise ValueError("A tool video requires a non-empty URL")
    # Validate the transport envelope without reading a local file or decoding/copying the media.
    if url.startswith("data:"):
        comma = url.find(",")
        if (
            not url.startswith("data:video/")
            or comma < 0
            or not url.endswith(";base64", 0, comma)
            or comma + 1 == len(url)
        ):
            raise ValueError("A tool video data URL requires a video MIME type and a base64 payload")
    elif url.startswith("file:"):
        parts = urlsplit(url)
        if parts.netloc not in ("", "localhost") or not parts.path.startswith("/") or parts.path == "/":
            raise ValueError("A tool video file URL requires an absolute local file path")
    return url


def chat_content_part_to_responses(value: dict) -> dict:
    """Map Chat text and media parts to their Responses spelling for replay."""
    if value.get("type") == "text":
        return {**value, "type": "input_text"}
    if value.get("type") == "image_url":
        image = value.get("image_url")
        if not isinstance(image, dict) or not isinstance(image.get("url"), str) or not image["url"].strip():
            raise ValueError("image_url requires a non-empty URL")
        return {"type": "input_image", "image_url": image["url"], "detail": image.get("detail", "auto")}
    if value.get("type") == "video_url":
        source = value.get("video_url")
        return {"type": "input_video", "video_url": source.get("url") if isinstance(source, dict) else source}
    return value


def _normalize_tool_output_part(value: object) -> object:
    if not isinstance(value, dict):
        return value
    value = chat_content_part_to_responses(value)
    if value.get("type") == "input_video":
        _validate_input_video_part(value)
        _tool_video_source(value.get("video_url", value.get("video")))
    return value


type _ToolOutputPart[SDKPart] = Annotated[
    SDKPart | NeMoGymInputVideoPart, BeforeValidator(_normalize_tool_output_part)
]


class NeMoGymEasyInputMessage(BaseModel):
    content: Union[str, NeMoGymResponseInputContentList]
    role: Literal["user", "assistant", "system", "developer"]
    type: Literal["message"] = "message"
    # Preserve the response phase when replaying the item.
    phase: Optional[Literal["commentary", "final_answer"]] = None
    # Codex can retain an item ID while omitting the provider's output status.
    id: Optional[str] = None

    @model_serializer(mode="wrap")
    def _serialize_without_missing_id(self, handler: Any) -> dict[str, Any]:
        payload = handler(self)
        if payload.get("id") is None:
            payload.pop("id", None)
        return payload


class NeMoGymMessage(BaseModel):
    content: NeMoGymResponseInputContentList
    role: Literal["user", "system", "developer"]
    status: Literal["in_progress", "completed", "incomplete"] = "completed"
    type: Literal["message"] = "message"


class NeMoGymFunctionCallOutput(BaseModel):
    """
    We copy openai.types.responses.response_input_param.FunctionCallOutput, originally a TypedDict, as a BaseModel here
    so that we can use it in the NeMoGymResponseOutputItem below and be consistent with the other ResponseOutputItem types.
    """

    call_id: str
    caller: Optional[FunctionCallOutputCaller] = None
    output: str | list[_ToolOutputPart[ResponseFunctionCallOutputItemParam]]
    type: Literal["function_call_output"] = "function_call_output"
    id: Optional[str] = None
    status: Optional[Literal["in_progress", "completed", "incomplete"]] = None


class NeMoGymResponseFunctionToolCall(BaseModel):
    caller: Optional[FunctionToolCallCaller] = None
    arguments: str
    call_id: str
    name: str
    type: Literal["function_call"] = "function_call"
    id: Optional[str] = None
    status: Optional[Literal["in_progress", "completed", "incomplete"]] = None
    # The namespace identifies the tool when names overlap.
    namespace: Optional[str] = None


class NeMoGymResponseMcpCall(McpCall):
    """A hosted-MCP tool call (OpenAI Responses ``mcp_call`` output item).

    Emitted when the upstream endpoint executes a tool *server-side* (e.g.
    NVIDIA-hosted gpt-oss surfacing its built-in python tool as MCP) instead of
    returning a client-executed ``function_call``. The ``output``/``error``
    fields are already populated by the server, so the agent parses and passes
    it through; there is no client-side execution and hence no training variant.

    Inherits the upstream ``McpCall`` typing and only relaxes the fields
    NVIDIA-hosted endpoints may omit or widen: ``id``/``server_label`` are made
    optional and ``status`` accepts any string (upstream pins it to a Literal).
    """

    type: Literal["mcp_call"] = "mcp_call"
    id: Optional[str] = None
    server_label: Optional[str] = None
    status: Optional[str] = None


class NeMoGymResponseMcpListTools(McpListTools):
    """A hosted-MCP tool listing (OpenAI Responses ``mcp_list_tools`` output item).

    Inherits the upstream ``McpListTools`` typing; only ``id``/``server_label``
    are relaxed to optional (NVIDIA-hosted endpoints may omit them) and ``tools``
    is widened to ``List[Any]`` so raw tool entries pass through without being
    coerced into the upstream ``McpListToolsTool`` schema.
    """

    type: Literal["mcp_list_tools"] = "mcp_list_tools"
    tools: List[Any] = Field(default_factory=list)
    id: Optional[str] = None
    server_label: Optional[str] = None


class NeMoGymResponseMcpApprovalRequest(McpApprovalRequest):
    """A hosted-MCP approval request (OpenAI Responses ``mcp_approval_request`` item).

    Inherits the upstream ``McpApprovalRequest`` typing; ``id``/``server_label``
    are relaxed to optional to tolerate endpoints that omit them.
    """

    type: Literal["mcp_approval_request"] = "mcp_approval_request"
    id: Optional[str] = None
    server_label: Optional[str] = None


class NeMoGymResponseFileSearchToolCall(ResponseFileSearchToolCall):
    """A hosted file-search call (OpenAI Responses ``file_search_call`` output item).

    The provider executes the search and returns the call in ``response.output``.
    Inherits the upstream typing unchanged.
    """


class NeMoGymResponseFunctionWebSearch(ResponseFunctionWebSearch):
    """A hosted web-search output item returned by the OpenAI Responses API."""

    # Hosted-tool output is provider-owned bookkeeping. Keep the SDK's typed
    # actions for shapes it knows, and preserve other action payloads opaquely
    # rather than coupling response validation to today's provider vocabulary.
    model_config = ConfigDict(extra="allow")

    # The live API can emit completed bookkeeping items without an action
    # object, so retain that valid omission instead of rejecting the response.
    action: Optional[Union[ActionSearch, ActionOpenPage, ActionFind, Dict[str, Any]]] = Field(
        default=None, union_mode="left_to_right"
    )

    @field_serializer("action", mode="wrap")
    def _serialize_action_as_received(self, action: Any, handler: Any, info: Any) -> Any:
        if isinstance(action, BaseModel):
            # Dump only the fields the provider sent so replayed payloads round-trip unchanged.
            return action.model_dump(
                mode="json" if info.mode_is_json() else "python",
                by_alias=bool(info.by_alias),
                exclude_unset=True,
                exclude_none=info.exclude_none,
            )
        return handler(action)

    @model_serializer(mode="wrap")
    def _serialize_without_inventing_action(self, handler: Any) -> dict[str, Any]:
        payload = handler(self)
        if "action" not in self.model_fields_set:
            payload.pop("action", None)
        return payload


class NeMoGymResponseComputerToolCall(ResponseComputerToolCall):
    """A computer-use action for the client to execute (``computer_call`` output item)."""


class NeMoGymImageGenerationCall(ImageGenerationCall):
    """A hosted image-generation call (OpenAI Responses ``image_generation_call`` output item)."""


class NeMoGymResponseCodeInterpreterToolCall(ResponseCodeInterpreterToolCall):
    """A hosted code-interpreter call (OpenAI Responses ``code_interpreter_call`` output item)."""


class NeMoGymResponseProgram(Program):
    """An OpenAI `program` item, kept with its opaque fingerprint for replay."""


class NeMoGymResponseProgramOutput(ProgramOutput):
    """The result of an OpenAI `program` item."""


class NeMoGymLocalShellCall(LocalShellCall):
    """A local-shell command for the client to execute (``local_shell_call`` output item)."""


class NeMoGymResponseCustomToolCall(ResponseCustomToolCall):
    """A client-executed custom tool call (OpenAI Responses ``custom_tool_call`` output item)."""


# These models represent client-supplied results for the calls above.
# The installed SDK defines them in ``response_input_item``.
class NeMoGymComputerCallOutput(ComputerCallOutput):
    """A computer-use result accepted in request input (``computer_call_output`` item)."""


class NeMoGymResponseComputerCallOutput(ResponseComputerToolCallOutputItem):
    """Provider output for a computer-use action, including ``status="failed"``."""


class NeMoGymResponseCustomToolCallOutput(ResponseCustomToolCallOutput):
    """The client's result of a custom tool call (``custom_tool_call_output`` item)."""

    # Client input permits omitted image detail, unlike the SDK's response-output model.
    output: str | ResponseFunctionCallOutputItemListParam


class NeMoGymResponseCustomToolCallOutputInputItem(ResponseCustomToolCallOutput):
    """A client-shaped tool result emitted in a native harness transcript."""


class NeMoGymResponseCustomToolCallOutputItem(ResponseCustomToolCallOutputItem):
    """Provider output for a custom tool call."""


class NeMoGymLocalShellCallOutput(LocalShellCallOutput):
    """The client's result of a local shell command (``local_shell_call_output`` item)."""


class NeMoGymResponseLocalShellCallOutput(OutputLocalShellCallOutput):
    """Provider output for a local shell command."""


class NeMoGymMcpApprovalResponse(McpApprovalResponse):
    """The client's answer to a hosted-MCP approval request (``mcp_approval_response`` item)."""


class NeMoGymResponseMcpApprovalResponse(OutputMcpApprovalResponse):
    """Provider output carrying an answer to a hosted-MCP approval request."""


# These output items must remain representable in Gym transcripts.
# Unsupported items cause non-streaming validation errors.
# The streaming path would otherwise omit them from replayed transcripts.


class NeMoGymResponseApplyPatchToolCall(ResponseApplyPatchToolCall):
    """A patch the model wants applied (``apply_patch_call`` output item)."""


class NeMoGymResponseApplyPatchToolCallOutput(ResponseApplyPatchToolCallOutput):
    """The client's result of applying a patch (``apply_patch_call_output`` item)."""


class NeMoGymResponseCompactionItem(ResponseCompactionItem):
    """An opaque context-compaction record the provider emits (``compaction`` item)."""


class NeMoGymResponseFunctionShellToolCall(ResponseFunctionShellToolCall):
    """A shell command the model wants run (``shell_call`` output item)."""


class NeMoGymResponseFunctionShellToolCallOutput(ResponseFunctionShellToolCallOutput):
    """The client's result of running a shell command (``shell_call_output`` item)."""


class NeMoGymResponseToolSearchCall(ResponseToolSearchCall):
    """A tool-search call (``tool_search_call`` output item)."""


class NeMoGymResponseToolSearchOutputItem(ResponseToolSearchOutputItem):
    """The result of a tool search (``tool_search_output`` item)."""


class NeMoGymCompactionTrigger(CompactionTrigger):
    """A request for the provider to compact the context (``compaction_trigger`` item).

    Gym preserves this input item when replaying the transcript.
    """


# Additional tool definitions sent with an input transcript.
class NeMoGymAdditionalTools(InputAdditionalTools):
    """Additional tool definitions accepted in request input."""


class NeMoGymResponseAdditionalTools(OutputAdditionalTools):
    """Additional tool definitions returned by the provider."""


class NeMoGymResponseInputText(ResponseInputTextParam):
    pass


class NeMoGymEasyInputMessageForTraining(NeMoGymEasyInputMessage, TokenIDLogProbMixin):
    pass


class NeMoGymMessageForTraining(NeMoGymMessage, TokenIDLogProbMixin):
    pass


class NeMoGymResponseOutputMessageForTraining(NeMoGymResponseOutputMessage, TokenIDLogProbMixin):
    pass


class NeMoGymResponseFunctionToolCallForTraining(NeMoGymResponseFunctionToolCall, TokenIDLogProbMixin):
    pass


class NeMoGymResponseReasoningItemForTraining(NeMoGymResponseReasoningItem, TokenIDLogProbMixin):
    pass


class NeMoGymResponseReasoningInputItemForTraining(NeMoGymResponseReasoningInputItem, TokenIDLogProbMixin):
    pass


class NeMoGymResponseCustomToolCallForTraining(NeMoGymResponseCustomToolCall, TokenIDLogProbMixin):
    pass


RESPONSES_TO_TRAIN = {
    NeMoGymEasyInputMessage: NeMoGymEasyInputMessageForTraining,
    NeMoGymMessage: NeMoGymMessageForTraining,
    NeMoGymResponseOutputMessage: NeMoGymResponseOutputMessageForTraining,
    NeMoGymResponseFunctionToolCall: NeMoGymResponseFunctionToolCallForTraining,
    NeMoGymResponseReasoningItem: NeMoGymResponseReasoningItemForTraining,
    NeMoGymResponseReasoningInputItem: NeMoGymResponseReasoningInputItemForTraining,
    NeMoGymResponseCustomToolCall: NeMoGymResponseCustomToolCallForTraining,
}

# The hosted-tool and client-executed call types have no variant here:
#   web_search_call, file_search_call, code_interpreter_call, image_generation_call,
#   mcp_call, computer_call, local_shell_call.
#
# training_variant_of() is reached only from the chat converter's _attach_token_information, which passes
# response_output[-1].
# That list is built by ChatCompletionsConverter._lift_assistant_message.
# It holds only NeMoGymResponseReasoningItem, NeMoGymResponseOutputMessage,
# NeMoGymResponseFunctionToolCall or NeMoGymResponseCustomToolCall (the
# function bridge's lift), all registered above.
#
# Each variant is also a member of the response item unions.
# Complete token metadata selects that variant.
#
# The upstream models permit extra fields.
# An item carrying token IDs without a declared variant still round-trips through its base class.
# Add a variant when a converter emits that type with sampled token IDs.


def training_variant_of(item_cls: type) -> type:
    """Return the ForTraining subclass that carries token IDs for ``item_cls``.

    Raises NotImplementedError rather than KeyError, so the message can name the class and the fix.
    Either register the pair in RESPONSES_TO_TRAIN, or stop attaching token IDs to that item.
    """
    try:
        return RESPONSES_TO_TRAIN[item_cls]
    except KeyError:
        raise NotImplementedError(
            f"{item_cls.__name__} has no ForTraining variant, so token IDs and logprobs cannot be "
            f"attached to it. Add it to RESPONSES_TO_TRAIN in nemo_gym/core/responses_api_types.py if the policy "
            f"samples this item's tokens; provider-executed hosted calls should not reach this path."
        ) from None


########################################
# Item union discrimination
########################################

# Route each item to one concrete model.
# Shared type literals use stable shape-based tags.
# Typeless input preserves the existing permissive fallback.
_SIMPLE_MESSAGE_ROLES = frozenset({"user", "system", "developer"})
_MESSAGE_ROLES = _SIMPLE_MESSAGE_ROLES | {"assistant"}
_ITEM_STATUSES = frozenset({"in_progress", "completed", "incomplete"})
_OUTPUT_CONTENT_PART_TYPES = frozenset({"output_text", "refusal"})
_TRAINING_TAG_SUFFIX = "__training"
# Tags whose models have a ForTraining variant registered in RESPONSES_TO_TRAIN.
_TRAINABLE_ITEM_TAGS = frozenset(
    {
        "easy_message",
        "input_message",
        "output_message",
        "function_call",
        "custom_tool_call",
        "reasoning",
        "reasoning_input",
    }
)

# Exact member class -> union tag, populated from the annotated unions defined below.
_RESPONSE_INPUT_ITEM_TAG_BY_CLASS: Dict[type, str] = {}
_RESPONSE_OUTPUT_ITEM_TAG_BY_CLASS: Dict[type, str] = {}


def _register_item_tags(item_union: Any, tag_by_class: Dict[type, str]) -> None:
    """Index each union member class by its Tag, so instances discriminate by class."""
    union_type = get_args(item_union)[0]
    for member in get_args(union_type):
        member_cls, *metadata = get_args(member)
        tag = next(meta for meta in metadata if isinstance(meta, Tag))
        tag_by_class[member_cls] = tag.tag


def _tag_for_item_instance(value: Any, tag_by_class: Dict[type, str]) -> Optional[str]:
    """Map an item instance to its nearest registered class tag."""
    for cls in type(value).__mro__:
        tag = tag_by_class.get(cls)
        if tag is not None:
            return tag
    return getattr(value, "type", None)


def _first_content_part_type(content: Any) -> Optional[str]:
    """Return the type of the first content part, or None for empty or non-list content."""
    if not isinstance(content, list) or not content:
        return None
    first_part = content[0]
    if isinstance(first_part, dict):
        return first_part.get("type") or ("refusal" if "refusal" in first_part else None)
    return getattr(first_part, "type", None)


def _discriminate_message_item(value: Dict[str, Any]) -> str:
    """Choose a message model from its role, content, and status."""
    content = value.get("content")
    if value.get("role") in _SIMPLE_MESSAGE_ROLES:
        if isinstance(content, list) and value.get("status") in _ITEM_STATUSES:
            return "input_message"
        return "easy_message"
    if isinstance(content, list):
        if content:
            if _first_content_part_type(content) in _OUTPUT_CONTENT_PART_TYPES:
                return "output_message"
        elif isinstance(value.get("id"), str) and value.get("status") is not None:
            # An imported transcript can retain an ID without provider status.
            # Validate explicit output status without inferring it from the ID.
            return "output_message"
    return "easy_message"


def _discriminate_untyped_input_item(value: Dict[str, Any]) -> str:
    """Infer a typeless input model or use the permissive fallback."""
    role = value.get("role")
    content = value.get("content")
    if role in _MESSAGE_ROLES and isinstance(content, (str, list)):
        tag = _discriminate_message_item(value)
        if tag == "output_message":
            if isinstance(value.get("id"), str):
                return tag
        elif _first_content_part_type(content) not in _OUTPUT_CONTENT_PART_TYPES:
            return tag
        return "mcp_list_tools"
    if (
        "role" not in value
        and isinstance(value.get("id"), str)
        and isinstance(content, list)
        and (not content or _first_content_part_type(content) in _OUTPUT_CONTENT_PART_TYPES)
    ):
        return "output_message"
    if "arguments" in value and "name" in value:
        return "function_call" if "call_id" in value else "mcp_call"
    if isinstance(value.get("call_id"), str) and "output" in value:
        return "function_call_output"
    if isinstance(value.get("id"), str) and isinstance(value.get("summary"), list):
        return "reasoning"
    return "mcp_list_tools"


def _training_variant_tag(tag: str, value: Dict[str, Any]) -> str:
    """Route to the ForTraining member when the item carries complete token metadata."""
    if tag in _TRAINABLE_ITEM_TAGS and REQUIRED_TOKEN_METADATA_FIELDS.issubset(value):
        return tag + _TRAINING_TAG_SUFFIX
    return tag


def _discriminate_response_input_item(value: Any) -> Optional[str]:
    """Pick the input union tag for a request item."""
    if not isinstance(value, dict):
        return _tag_for_item_instance(value, _RESPONSE_INPUT_ITEM_TAG_BY_CLASS)

    item_type = value.get("type")
    if item_type == "message":
        tag = _discriminate_message_item(value)
    elif isinstance(item_type, str):
        tag = item_type
    elif item_type is None:
        tag = _discriminate_untyped_input_item(value)
    else:
        return None
    if tag == "reasoning" and "id" not in value:
        tag = "reasoning_input"
    return _training_variant_tag(tag, value)


def _discriminate_response_output_item(value: Any) -> Optional[str]:
    """Pick the output union tag for a response item."""
    if not isinstance(value, dict):
        return _tag_for_item_instance(value, _RESPONSE_OUTPUT_ITEM_TAG_BY_CLASS)

    item_type = value.get("type")
    if item_type == "message":
        tag = _discriminate_message_item(value)
    elif isinstance(item_type, str) and item_type in {"function_call_output", "custom_tool_call_output"}:
        # The SDK output item additionally requires an id and a status; results without
        # them only fit the request-input model.
        if isinstance(value.get("id"), str) and value.get("status") in _ITEM_STATUSES:
            tag = item_type
        else:
            tag = item_type + "_input"
    elif isinstance(item_type, str):
        tag = item_type
    else:
        # _require_response_output_item_type already rejected untyped dicts.
        return None
    return _training_variant_tag(tag, value)


NeMoGymResponseInputItem = Annotated[
    Union[
        Annotated[NeMoGymEasyInputMessage, Tag("easy_message")],
        Annotated[NeMoGymMessage, Tag("input_message")],
        Annotated[NeMoGymResponseOutputMessage, Tag("output_message")],
        Annotated[NeMoGymResponseFunctionToolCall, Tag("function_call")],
        Annotated[NeMoGymFunctionCallOutput, Tag("function_call_output")],
        Annotated[NeMoGymResponseReasoningItem, Tag("reasoning")],
        Annotated[NeMoGymResponseReasoningInputItem, Tag("reasoning_input")],
        Annotated[NeMoGymResponseMcpCall, Tag("mcp_call")],
        Annotated[NeMoGymResponseMcpListTools, Tag("mcp_list_tools")],
        Annotated[NeMoGymResponseMcpApprovalRequest, Tag("mcp_approval_request")],
        # The SDK includes these items in both response output and request input.
        # Outputs are replayed as input on subsequent turns.
        Annotated[NeMoGymResponseFileSearchToolCall, Tag("file_search_call")],
        Annotated[NeMoGymResponseFunctionWebSearch, Tag("web_search_call")],
        Annotated[NeMoGymResponseComputerToolCall, Tag("computer_call")],
        Annotated[NeMoGymImageGenerationCall, Tag("image_generation_call")],
        Annotated[NeMoGymResponseCodeInterpreterToolCall, Tag("code_interpreter_call")],
        Annotated[NeMoGymResponseProgram, Tag("program")],
        Annotated[NeMoGymResponseProgramOutput, Tag("program_output")],
        Annotated[NeMoGymLocalShellCall, Tag("local_shell_call")],
        Annotated[NeMoGymResponseCustomToolCall, Tag("custom_tool_call")],
        Annotated[NeMoGymComputerCallOutput, Tag("computer_call_output")],
        Annotated[NeMoGymResponseCustomToolCallOutput, Tag("custom_tool_call_output")],
        Annotated[NeMoGymLocalShellCallOutput, Tag("local_shell_call_output")],
        Annotated[NeMoGymMcpApprovalResponse, Tag("mcp_approval_response")],
        # Codex tool family and context management.
        Annotated[NeMoGymResponseApplyPatchToolCall, Tag("apply_patch_call")],
        Annotated[NeMoGymResponseApplyPatchToolCallOutput, Tag("apply_patch_call_output")],
        Annotated[NeMoGymResponseCompactionItem, Tag("compaction")],
        Annotated[NeMoGymResponseFunctionShellToolCall, Tag("shell_call")],
        Annotated[NeMoGymResponseFunctionShellToolCallOutput, Tag("shell_call_output")],
        Annotated[NeMoGymResponseToolSearchCall, Tag("tool_search_call")],
        Annotated[NeMoGymResponseToolSearchOutputItem, Tag("tool_search_output")],
        Annotated[NeMoGymCompactionTrigger, Tag("compaction_trigger")],
        Annotated[NeMoGymAdditionalTools, Tag("additional_tools")],
        # Training variants.
        Annotated[NeMoGymEasyInputMessageForTraining, Tag("easy_message__training")],
        Annotated[NeMoGymMessageForTraining, Tag("input_message__training")],
        Annotated[NeMoGymResponseOutputMessageForTraining, Tag("output_message__training")],
        Annotated[NeMoGymResponseFunctionToolCallForTraining, Tag("function_call__training")],
        Annotated[NeMoGymResponseCustomToolCallForTraining, Tag("custom_tool_call__training")],
        Annotated[NeMoGymResponseReasoningItemForTraining, Tag("reasoning__training")],
        Annotated[NeMoGymResponseReasoningInputItemForTraining, Tag("reasoning_input__training")],
    ],
    Discriminator(_discriminate_response_input_item),
    BeforeValidator(_validate_atomic_token_metadata),
]
_register_item_tags(NeMoGymResponseInputItem, _RESPONSE_INPUT_ITEM_TAG_BY_CLASS)
NeMoGymResponseInput: TypeAlias = List[NeMoGymResponseInputItem]


def _normalize_output_item_for_replay(item: Any) -> Any:
    """Convert a provider output item for request replay."""
    if isinstance(item, BaseModel):
        # Keep typed items intact unless their provider metadata needs to change for request replay.
        item_type = getattr(item, "type", None)
        if item_type not in {"additional_tools", "computer_call_output", "custom_tool_call_output"}:
            return item
        item = item.model_dump(exclude_unset=True)
        item.setdefault("type", item_type)
    if not isinstance(item, dict):
        return item

    item_type = item.get("type")
    if item_type == "additional_tools" and item.get("role") != "developer":
        item = item.copy()
        item["role"] = "developer"
    elif item_type == "computer_call_output" and item.get("status") == "failed":
        item = item.copy()
        item.pop("status")
    elif item_type == "custom_tool_call_output" and "status" in item:
        # Provider output has a status; the SDK's request-input item does not.
        # Preserve the tool result and its IDs while removing only that metadata.
        if item["status"] not in _ITEM_STATUSES:
            raise ValueError("Invalid provider custom-tool output status")
        item = item.copy()
        item.pop("status")
    return item


def _normalize_tool_for_replay(tool: Any) -> Any:
    """Convert a provider response tool for request replay."""
    if isinstance(tool, BaseModel):
        tool = tool.model_dump()
    if not isinstance(tool, dict) or "defer_loading" not in tool or tool["defer_loading"] is not None:
        return tool

    tool = tool.copy()
    tool["defer_loading"] = False
    return tool


# The request tool and tool-choice types below override each SDK Iterable field with a List.
# Pydantic validates an Iterable into a lazy iterator that can be read only once.
# A request holding one cannot be encoded by orjson, cannot be deep-copied,
# and returns an empty list on its second serialization.


class NeMoGymContainerNetworkPolicyAllowlistParam(ContainerNetworkPolicyAllowlistParam, total=False):
    domain_secrets: List[ContainerNetworkPolicyDomainSecretParam]


NeMoGymContainerNetworkPolicyParam: TypeAlias = Union[
    ContainerNetworkPolicyDisabledParam, NeMoGymContainerNetworkPolicyAllowlistParam
]


class NeMoGymContainerAutoParam(ContainerAutoParam, total=False):
    network_policy: NeMoGymContainerNetworkPolicyParam
    skills: List[Union[SkillReferenceParam, InlineSkillParam]]


class NeMoGymLocalEnvironmentParam(LocalEnvironmentParam, total=False):
    skills: List[LocalSkillParam]


class NeMoGymFunctionShellToolParam(FunctionShellToolParam, total=False):
    environment: Optional[Union[NeMoGymContainerAutoParam, NeMoGymLocalEnvironmentParam, ContainerReferenceParam]]


class NeMoGymCodeInterpreterContainerAutoParam(CodeInterpreterContainerCodeInterpreterToolAuto, total=False):
    network_policy: NeMoGymContainerNetworkPolicyParam


class NeMoGymCodeInterpreterToolParam(CodeInterpreter, total=False):
    container: Required[Union[str, NeMoGymCodeInterpreterContainerAutoParam]]


class NeMoGymCompoundFilter(CompoundFilter, total=False):
    # The SDK types each nested filter as ComparisonFilter or object, so a nested compound filter stays a plain dict.
    filters: Required[List[Union[ComparisonFilter, object]]]


class NeMoGymFileSearchToolParam(FileSearchToolParam, total=False):
    filters: Optional[Union[ComparisonFilter, NeMoGymCompoundFilter]]


class NeMoGymNamespaceToolParam(NamespaceToolParam, total=False):
    tools: Required[List[NamespaceToolParamTool]]


# Same members in the same order as openai.types.responses.ToolParam, so union validation is unchanged.
NeMoGymToolParam: TypeAlias = Union[
    FunctionToolParam,
    NeMoGymFileSearchToolParam,
    ComputerToolParam,
    ComputerUsePreviewToolParam,
    WebSearchToolParam,
    Mcp,
    NeMoGymCodeInterpreterToolParam,
    ProgrammaticToolCalling,
    ImageGeneration,
    LocalShell,
    NeMoGymFunctionShellToolParam,
    CustomToolParam,
    NeMoGymNamespaceToolParam,
    ToolSearchToolParam,
    WebSearchPreviewToolParam,
    ApplyPatchToolParam,
]


class NeMoGymToolChoiceAllowedParam(ToolChoiceAllowedParam, total=False):
    tools: Required[List[Dict[str, object]]]


# Same members in the same order as openai.types.responses.response_create_params.ToolChoice.
NeMoGymToolChoice: TypeAlias = Union[
    ToolChoiceOptions,
    NeMoGymToolChoiceAllowedParam,
    ToolChoiceTypesParam,
    ToolChoiceFunctionParam,
    ToolChoiceMcpParam,
    ToolChoiceCustomParam,
    ToolChoiceSpecificProgrammaticToolCallingParam,
    ToolChoiceApplyPatchParam,
    ToolChoiceShellParam,
]


class NeMoGymResponseCreateParamsNonStreaming(BaseModel):
    """
    This class is a copy of openai.types.responses.response_create_params.ResponseCreateParamsNonStreaming
    We make a copy of it here since ResponseCreateParamsNonStreaming is a TypedDict with no strict validation.
    We need to do server side validation here.
    """

    model_config = ConfigDict(extra="forbid")

    @model_validator(mode="before")
    @classmethod
    def normalize_output_items_for_replay(cls, value: Any) -> Any:
        """Normalize response-derived fields before request validation.

        The method name is retained for compatibility; replayed tools are normalized too.
        """
        if not isinstance(value, dict):
            return value
        value = value.copy()
        if isinstance(value.get("input"), list):
            value["input"] = [_normalize_output_item_for_replay(item) for item in value["input"]]
        if isinstance(value.get("tools"), list):
            value["tools"] = [_normalize_tool_for_replay(tool) for tool in value["tools"]]
        return value

    background: Optional[bool] = None
    include: Optional[List[ResponseIncludable]] = None
    input: Union[str, NeMoGymResponseInput]
    instructions: Optional[str] = None
    max_output_tokens: Optional[int] = None
    max_tool_calls: Optional[int] = None
    metadata: Optional[Metadata] = None
    model: Optional[ResponsesModel] = None
    parallel_tool_calls: bool = True  # OpenAI default
    previous_response_id: Optional[str] = None
    prompt: Optional[ResponsePromptParam] = None
    reasoning: Optional[Reasoning] = None
    service_tier: Optional[Literal["auto", "default", "flex", "scale", "priority"]] = None
    store: Optional[bool] = None
    # These fields mirror the SDK request schema.
    # Missing fields cause non-streaming validation errors.
    # The streaming sanitizer would otherwise remove them.
    context_management: Optional[List[ContextManagement]] = None
    conversation: Union[str, ResponseConversationParamParam, None] = None
    moderation: Optional[Moderation] = None
    prompt_cache_key: Optional[str] = None
    prompt_cache_retention: Optional[Literal["in_memory", "24h"]] = None
    prompt_cache_options: Optional[ResponsesPromptCacheOptions] = None
    safety_identifier: Optional[str] = None
    stream_options: Optional[StreamOptions] = None
    temperature: Optional[float] = None
    text: Optional[ResponseTextConfigParam] = None
    tool_choice: NeMoGymToolChoice = "auto"  # OpenAI default
    # Override the Iterable to avoid lazy iterators in Pydantic validation.
    tools: List[NeMoGymToolParam] = Field(default_factory=list)
    top_logprobs: Optional[int] = None
    top_p: Optional[float] = None
    truncation: Optional[Literal["auto", "disabled"]] = None
    user: Optional[str] = None
    stream: Optional[Literal[False]] = None


########################################
# Responses API outputs
########################################


def _require_response_output_item_type(value: Any) -> Any:
    """Prevent an untagged output item from being coerced into the wrong union member."""
    if isinstance(value, dict) and "type" not in value:
        raise ValueError("Responses API output items must include a type discriminator")
    return value


class NeMoGymResponseFunctionCallOutput(ResponseFunctionToolCallOutputItem):
    """Provider output for a function call result."""

    output: str | list[_ToolOutputPart[OutputOutputContentList]]


NeMoGymResponseOutputItem = Annotated[
    Union[
        Annotated[NeMoGymResponseOutputMessage, Tag("output_message")],
        Annotated[NeMoGymResponseFunctionToolCall, Tag("function_call")],
        Annotated[NeMoGymResponseFunctionCallOutput, Tag("function_call_output")],
        Annotated[NeMoGymResponseReasoningItem, Tag("reasoning")],
        Annotated[NeMoGymResponseMcpCall, Tag("mcp_call")],
        Annotated[NeMoGymResponseMcpListTools, Tag("mcp_list_tools")],
        Annotated[NeMoGymResponseMcpApprovalRequest, Tag("mcp_approval_request")],
        Annotated[NeMoGymResponseFileSearchToolCall, Tag("file_search_call")],
        Annotated[NeMoGymResponseFunctionWebSearch, Tag("web_search_call")],
        Annotated[NeMoGymResponseComputerToolCall, Tag("computer_call")],
        Annotated[NeMoGymImageGenerationCall, Tag("image_generation_call")],
        Annotated[NeMoGymResponseCodeInterpreterToolCall, Tag("code_interpreter_call")],
        Annotated[NeMoGymResponseProgram, Tag("program")],
        Annotated[NeMoGymResponseProgramOutput, Tag("program_output")],
        Annotated[NeMoGymLocalShellCall, Tag("local_shell_call")],
        Annotated[NeMoGymResponseCustomToolCall, Tag("custom_tool_call")],
        Annotated[NeMoGymResponseComputerCallOutput, Tag("computer_call_output")],
        Annotated[NeMoGymResponseCustomToolCallOutputItem, Tag("custom_tool_call_output")],
        Annotated[NeMoGymResponseLocalShellCallOutput, Tag("local_shell_call_output")],
        Annotated[NeMoGymResponseMcpApprovalResponse, Tag("mcp_approval_response")],
        Annotated[NeMoGymResponseApplyPatchToolCall, Tag("apply_patch_call")],
        Annotated[NeMoGymResponseApplyPatchToolCallOutput, Tag("apply_patch_call_output")],
        Annotated[NeMoGymResponseCompactionItem, Tag("compaction")],
        Annotated[NeMoGymResponseFunctionShellToolCall, Tag("shell_call")],
        Annotated[NeMoGymResponseFunctionShellToolCallOutput, Tag("shell_call_output")],
        Annotated[NeMoGymResponseToolSearchCall, Tag("tool_search_call")],
        Annotated[NeMoGymResponseToolSearchOutputItem, Tag("tool_search_output")],
        Annotated[NeMoGymResponseAdditionalTools, Tag("additional_tools")],
        # Local agents include prompt messages and function results in returned trajectories.
        # Accept their request models alongside the SDK output models.
        Annotated[NeMoGymEasyInputMessage, Tag("easy_message")],
        Annotated[NeMoGymMessage, Tag("input_message")],
        Annotated[NeMoGymFunctionCallOutput, Tag("function_call_output_input")],
        Annotated[NeMoGymResponseCustomToolCallOutputInputItem, Tag("custom_tool_call_output_input")],
        Annotated[NeMoGymEasyInputMessageForTraining, Tag("easy_message__training")],
        Annotated[NeMoGymMessageForTraining, Tag("input_message__training")],
        Annotated[NeMoGymResponseOutputMessageForTraining, Tag("output_message__training")],
        Annotated[NeMoGymResponseFunctionToolCallForTraining, Tag("function_call__training")],
        Annotated[NeMoGymResponseCustomToolCallForTraining, Tag("custom_tool_call__training")],
        Annotated[NeMoGymResponseReasoningItemForTraining, Tag("reasoning__training")],
    ],
    Discriminator(_discriminate_response_output_item),
    BeforeValidator(_validate_atomic_token_metadata),
    BeforeValidator(_require_response_output_item_type),
]
_register_item_tags(NeMoGymResponseOutputItem, _RESPONSE_OUTPUT_ITEM_TAG_BY_CLASS)


class NeMoGymResponseInputTokensDetails(ResponseInputTokensDetails):
    cached_tokens: Optional[int]
    cache_write_tokens: Optional[int] = None


class NeMoGymResponseOutputTokensDetails(ResponseOutputTokensDetails):
    reasoning_tokens: Optional[int]


class NeMoGymResponseUsage(ResponseUsage):
    """Token usage of a response; for an agent, the sum over its policy-model responses that finished.

    A detail such as ``input_tokens_details.cached_tokens`` (cache reads) is the count the model or
    harness reported. When it reported none, or reported a zero that only stands for "absent", set
    None: consumers read 0 as a measured "no cache hits". Use 0 only for a known zero, such as a
    response that made no model call, and say why in a comment. Use ``accumulate_response_usage``
    or ``sum_from_list`` to add usages; they keep an unknown detail unknown.
    """

    input_tokens_details: NeMoGymResponseInputTokensDetails
    output_tokens_details: NeMoGymResponseOutputTokensDetails

    @classmethod
    def sum_from_list(cls, usages: List["NeMoGymResponseUsage"]) -> "NeMoGymResponseUsage":
        total = None
        for usage in usages:
            total = accumulate_response_usage(total, usage)
        if total is not None:
            return total
        # The sum over no responses is a known zero, details included.
        return cls(
            input_tokens=0,
            input_tokens_details=NeMoGymResponseInputTokensDetails(cached_tokens=0, cache_write_tokens=0),
            output_tokens=0,
            output_tokens_details=NeMoGymResponseOutputTokensDetails(reasoning_tokens=0),
            total_tokens=0,
        )


def _add_optional_token_counts(left: Optional[int], right: Optional[int]) -> Optional[int]:
    """Add reported token counts without turning an unknown count into a measurement."""
    if left is None or right is None:
        return None
    return left + right


def accumulate_response_usage(
    total: Optional[NeMoGymResponseUsage], additional: Optional[NeMoGymResponseUsage]
) -> Optional[NeMoGymResponseUsage]:
    """Accumulate top-level and detailed response token counts."""
    if additional is None:
        return total
    if total is None:
        return additional.model_copy(deep=True)

    result = total.model_copy(deep=True)
    result.input_tokens += additional.input_tokens
    result.output_tokens += additional.output_tokens
    result.total_tokens += additional.total_tokens
    if result.input_tokens_details is not None and additional.input_tokens_details is not None:
        result.input_tokens_details.cache_write_tokens = _add_optional_token_counts(
            result.input_tokens_details.cache_write_tokens,
            additional.input_tokens_details.cache_write_tokens,
        )
        result.input_tokens_details.cached_tokens = _add_optional_token_counts(
            result.input_tokens_details.cached_tokens,
            additional.input_tokens_details.cached_tokens,
        )
    if result.output_tokens_details is not None and additional.output_tokens_details is not None:
        result.output_tokens_details.reasoning_tokens = _add_optional_token_counts(
            result.output_tokens_details.reasoning_tokens,
            additional.output_tokens_details.reasoning_tokens,
        )
    return result


class NeMoGymResponse(Response):
    output: List[NeMoGymResponseOutputItem]
    usage: Optional[NeMoGymResponseUsage] = None
    metrics: Optional[Dict[str, JsonValue]] = None
    # OpenAI-compatible providers may return provider-specific service-tier names.
    # The OpenAI SDK's Literal may not include those names.
    # Preserve the reported value.
    service_tier: Optional[str] = None


########################################
# Chat Completion API outputs
########################################


class NeMoGymFunction(BaseModel):
    arguments: str
    name: str


class NeMoGymChatCompletionMessageToolCall(ChatCompletionMessageToolCall):
    function: NeMoGymFunction


class NeMoGymChatCompletionMessageCustomToolCall(ChatCompletionMessageCustomToolCall):
    pass


NeMoGymChatCompletionMessageToolCallUnion = Annotated[
    Union[
        NeMoGymChatCompletionMessageToolCall,
        NeMoGymChatCompletionMessageCustomToolCall,
    ],
    Field(discriminator="type"),
]


class NeMoGymChatCompletionMessage(ChatCompletionMessage):
    tool_calls: Optional[List[NeMoGymChatCompletionMessageToolCallUnion]] = None


class NeMoGymChatCompletionMessageForTraining(NeMoGymChatCompletionMessage, TokenIDLogProbMixin):
    pass


NeMoGymChatCompletionOutputMessage: TypeAlias = Annotated[
    Union[NeMoGymChatCompletionMessage, NeMoGymChatCompletionMessageForTraining],
    BeforeValidator(_validate_atomic_token_metadata),
]


class NeMoGymChoice(Choice):
    message: NeMoGymChatCompletionOutputMessage

    @model_validator(mode="before")
    @classmethod
    def normalize_repetition_finish_reason(cls, value: Any) -> Any:
        """Retain vLLM's repetition cause while using the SDK's stop category."""
        if isinstance(value, dict) and value.get("finish_reason") == "repetition":
            return {**value, "finish_reason": "stop", "native_finish_reason": "repetition"}
        return value


class NeMoGymChatCompletion(ChatCompletion):
    choices: List[NeMoGymChoice]
    metrics: Optional[Dict[str, JsonValue]] = None
    # Providers can return deployment-specific tiers. Accept any string.
    service_tier: Optional[str] = None

    @model_validator(mode="before")
    @classmethod
    def keep_malformed_cache_write_unknown(cls, value: Any) -> Any:
        """Treat a reported ``cache_write_tokens`` that is not an integer as unreported.

        The SDK field would coerce ``true`` to 1 or ``"60"`` to 60, a count the model-call record of the same payload
        rejects, and a coerced value would hide a valid count in another spelling.
        """
        usage = value.get("usage") if isinstance(value, dict) else None
        details = usage.get("prompt_tokens_details") if isinstance(usage, dict) else None
        written = details.get("cache_write_tokens") if isinstance(details, dict) else None
        if written is None or type(written) is int:
            return value
        return {**value, "usage": {**usage, "prompt_tokens_details": {**details, "cache_write_tokens": None}}}


########################################
# Chat Completion API inputs
########################################


class NeMoGymFunctionDefinition(FunctionDefinition):
    pass


class NeMoGymChatCompletionToolParam(ChatCompletionToolParam):
    function: Required[NeMoGymFunctionDefinition]


class NeMoGymChatCompletionCustomToolParam(ChatCompletionCustomToolParam):
    pass


NeMoGymChatCompletionToolUnionParam = Annotated[
    Union[
        NeMoGymChatCompletionToolParam,
        NeMoGymChatCompletionCustomToolParam,
    ],
    Field(discriminator="type"),
]


class NeMoGymChatCompletionContentPartTextParam(ChatCompletionContentPartTextParam):
    pass


class NeMoGymChatCompletionContentPartImageParam(ChatCompletionContentPartImageParam):
    pass


class NeMoGymInputAudio(TypedDict, total=False):
    """``input_audio`` payload of a chat content part, with an open ``format`` token.

    Declared on its own rather than subclassing the SDK's ``InputAudio`` (and the content
    part likewise rather than ``ChatCompletionContentPartInputAudioParam``): the SDK types
    ``format`` as ``Literal["wav", "mp3"]``, and a TypedDict subclass may not change the
    type of an inherited field (PEP 589). A widened subclass would fail type checking and
    would claim to be an SDK ``InputAudio`` while carrying formats that contract forbids.
    vLLM and OpenAI-compatible gateways build a ``data:audio/<format>`` URL and decode by
    content, so callers may send m4a/flac/ogg/aac/aiff to self-hosted audio models.
    """

    data: Required[str]
    format: Required[str]


class NeMoGymChatCompletionContentPartInputAudioParam(TypedDict, total=False):
    type: Required[Literal["input_audio"]]
    input_audio: Required[NeMoGymInputAudio]


class NeMoGymChatCompletionContentPartFileParam(ChatCompletionContentPartFileParam):
    pass


class NeMoGymChatCompletionContentPartVideoUrlParam(TypedDict, total=False):
    video_url: Required[Union[str, Dict[str, Any]]]
    type: Required[Literal["video_url"]]


def _tool_video_url(value: object) -> object:
    if isinstance(value, dict) and value.get("type") == "video_url":
        source = value.get("video_url")
        url = _tool_video_source(source)
        if isinstance(source, str):
            return {**value, "video_url": {"url": url}}
    return value


NeMoGymChatCompletionContentPartParam = Union[
    NeMoGymChatCompletionContentPartTextParam,
    NeMoGymChatCompletionContentPartImageParam,
    NeMoGymChatCompletionContentPartInputAudioParam,
    NeMoGymChatCompletionContentPartFileParam,
    NeMoGymChatCompletionContentPartVideoUrlParam,
]


class NeMoGymChatCompletionUserMessageParam(ChatCompletionUserMessageParam):
    # Override the iterable which is annoying to work with.
    content: Required[Union[str, List[NeMoGymChatCompletionContentPartParam]]]


class NeMoGymChatCompletionSystemMessageParam(ChatCompletionSystemMessageParam):
    # Override the iterable which is annoying to work with.
    content: Required[Union[str, List[NeMoGymChatCompletionContentPartTextParam]]]


class NeMoGymChatCompletionDeveloperMessageParam(ChatCompletionDeveloperMessageParam):
    # Override the iterable which is annoying to work with.
    content: Required[Union[str, List[NeMoGymChatCompletionContentPartTextParam]]]


class NeMoGymChatCompletionMessageToolCallFunctionParam(TypedDict, total=False):
    arguments: Required[str]
    name: Required[str]


class NeMoGymChatCompletionMessageToolCallParam(ChatCompletionMessageToolCallParam):
    function: NeMoGymChatCompletionMessageToolCallFunctionParam


class NeMoGymChatCompletionMessageCustomToolCallParam(ChatCompletionMessageCustomToolCallParam):
    pass


NeMoGymChatCompletionMessageToolCallUnionParam = Annotated[
    Union[
        NeMoGymChatCompletionMessageToolCallParam,
        NeMoGymChatCompletionMessageCustomToolCallParam,
    ],
    Field(discriminator="type"),
]


# Outer tool-call keys that agents replay from a model response but that carry no meaning in a request:
# - "name" duplicates the nested function.name or custom.name.
# - "index" is a position in a streamed response, which some providers also return on non-streaming tool calls.
_REDUNDANT_OUTER_TOOL_CALL_KEYS = ("name", "index")


def _strip_outer_tool_call_names(value: Any) -> Any:
    """Copy tool calls carrying a redundant outer key and remove only those keys.

    Every other unknown key stays a validation error, so provider state an agent needs to replay is never dropped.
    """
    if not isinstance(value, list):
        return value

    normalized = None
    for index, tool_call in enumerate(value):
        if not isinstance(tool_call, dict) or tool_call.keys().isdisjoint(_REDUNDANT_OUTER_TOOL_CALL_KEYS):
            continue
        if normalized is None:
            normalized = list(value)
        normalized[index] = {
            key: field for key, field in tool_call.items() if key not in _REDUNDANT_OUTER_TOOL_CALL_KEYS
        }

    return value if normalized is None else normalized


NeMoGymChatCompletionMessageToolCallsParam: TypeAlias = Annotated[
    List[NeMoGymChatCompletionMessageToolCallUnionParam],
    BeforeValidator(_strip_outer_tool_call_names),
]


class NeMoGymChatCompletionAssistantMessageParam(ChatCompletionAssistantMessageParam, total=False):
    # Override the iterable which is annoying to work with.
    content: Union[str, List[ContentArrayOfContentPart], None]
    tool_calls: Optional[NeMoGymChatCompletionMessageToolCallsParam] = None
    # Some harnesses replay reasoning on assistant history in Chat Completions.
    reasoning_content: str | None
    reasoning: str | None
    # Provider-signed thinking (LiteLLM's Anthropic `thinking_blocks`), replayed verbatim.
    thinking_blocks: List[Dict[str, Any]]


class NeMoGymChatCompletionAssistantMessageForTrainingParam(
    NeMoGymChatCompletionAssistantMessageParam, TokenIDLogProbTypedDictMixin
):
    pass


class NeMoGymChatCompletionToolMessageParam(ChatCompletionToolMessageParam):
    # Engines with multimodal tool templates can render these parts inside their own tool result.
    content: Required[
        str
        | list[
            NeMoGymChatCompletionContentPartTextParam
            | NeMoGymChatCompletionContentPartImageParam
            | Annotated[NeMoGymChatCompletionContentPartVideoUrlParam, BeforeValidator(_tool_video_url)]
        ]
    ]
    # Not in the OpenAI SDK type. OpenHands' Message serializer includes name
    # alongside tool_call_id on tool-result messages.
    name: NotRequired[str]


class NeMoGymFunctionToolParam(FunctionToolParam):
    pass


def _discriminate_chat_message(value: Any) -> Optional[str]:
    """Pick the chat message member from its role, and the training variant when token metadata is present.

    Without a discriminator Pydantic validates each message against every member of the union to find
    the best match; the role already decides it. For a ``dict`` message, ``_validate_atomic_token_metadata``
    has run first, so one token field means all the required ones are present. Any other mapping skips
    that check and is still rejected by the training member's own required fields.
    """
    if not isinstance(value, Mapping):
        return None
    role = value.get("role")
    if role == "assistant" and "prompt_token_ids" in value:
        return "assistant__training"
    return role if isinstance(role, str) else None


NeMoGymChatCompletionMessageParam: TypeAlias = Annotated[
    Union[
        Annotated[NeMoGymChatCompletionDeveloperMessageParam, Tag("developer")],
        Annotated[NeMoGymChatCompletionSystemMessageParam, Tag("system")],
        Annotated[NeMoGymChatCompletionUserMessageParam, Tag("user")],
        Annotated[NeMoGymChatCompletionAssistantMessageParam, Tag("assistant")],
        Annotated[NeMoGymChatCompletionToolMessageParam, Tag("tool")],
        # Keep deprecated function messages out of this union.
        # NeMoGymChatCompletionFunctionMessageParam,
        # Training variants.
        Annotated[NeMoGymChatCompletionAssistantMessageForTrainingParam, Tag("assistant__training")],
    ],
    Discriminator(
        _discriminate_chat_message,
        custom_error_type="chat_message_role",
        custom_error_message="Chat message needs a 'role' of developer, system, user, assistant or tool",
    ),
    BeforeValidator(_validate_atomic_token_metadata),
]


class NeMoGymChatCompletionPredictionContentParam(ChatCompletionPredictionContentParam):
    # Override the Iterable to avoid lazy iterators in Pydantic validation.
    content: Required[Union[str, List[NeMoGymChatCompletionContentPartTextParam]]]


class NeMoGymChatCompletionAllowedToolsParam(ChatCompletionAllowedToolsParam):
    # Override the Iterable to avoid lazy iterators in Pydantic validation.
    tools: Required[List[Dict[str, object]]]


class NeMoGymChatCompletionAllowedToolChoiceParam(ChatCompletionAllowedToolChoiceParam):
    allowed_tools: Required[NeMoGymChatCompletionAllowedToolsParam]


# Same members in the same order as openai.types.chat.ChatCompletionToolChoiceOptionParam.
NeMoGymChatCompletionToolChoiceOptionParam: TypeAlias = Union[
    Literal["none", "auto", "required"],
    NeMoGymChatCompletionAllowedToolChoiceParam,
    ChatCompletionNamedToolChoiceParam,
    ChatCompletionNamedToolChoiceCustomParam,
]


# Provider extensions accepted by the strict chat request model beyond the
# OpenAI SDK's own field set. Tests pin the model's fields to SDK ∪ this set so
# unknown keys keep failing validation while these documented contracts pass.
CHAT_REQUEST_PROVIDER_EXTENSION_FIELDS = frozenset({"chat_template_kwargs", "thinking", "output_config"})

# Client-only fields sent by harnesses such as OpenHands. The strict chat request model
# accepts them so the request is not rejected with a 422, but never serializes them, so
# they are not forwarded to the backend.
CHAT_REQUEST_IGNORED_CLIENT_FIELDS = frozenset({"aws_region_name"})


class NeMoGymChatCompletionCreateParamsNonStreaming(BaseModel):
    model_config = ConfigDict(extra="forbid")

    @model_validator(mode="before")
    @classmethod
    def drop_empty_assistant_annotations(cls, value: Any) -> Any:
        """Accept response history replayed by Copilot without a response-only empty field.

        The SDK serializes absent Chat Completion annotations as null, and providers may
        return an empty list. Copilot replays the entire message; annotations are not a
        Chat request field. Non-empty values still fail strict validation instead of
        silently losing citation information.
        """
        if not isinstance(value, dict) or not isinstance(value.get("messages"), list):
            return value
        return {
            **value,
            "messages": [
                {key: item for key, item in message.items() if key != "annotations"}
                if isinstance(message, dict) and message.get("role") == "assistant" and not message.get("annotations")
                else message
                for message in value["messages"]
            ],
        }

    @model_validator(mode="before")
    @classmethod
    def drop_copilot_message_source(cls, value: object) -> object:
        """Remove Copilot's client-only provenance from replayed messages.

        Copilot attaches this UI metadata to background tool results. It is not
        Chat Completion model input; retain the tool content and call identity.
        """
        if not isinstance(value, dict) or not isinstance(value.get("messages"), list):
            return value
        return {
            **value,
            "messages": [
                {key: item for key, item in message.items() if key != "__copilotMessageSource"}
                if isinstance(message, dict)
                else message
                for message in value["messages"]
            ],
        }

    @model_validator(mode="before")
    @classmethod
    def drop_harness_message_hints(cls, value: Any) -> Any:
        """Drop ``provider_specific_fields`` and ``cache_control`` from message history.

        litellm's ``Message.model_dump()`` emits ``provider_specific_fields`` on every
        assistant turn (holding response fields it does not model, such as ``refusal``),
        and harnesses built on litellm replay the dump verbatim. Harnesses such as NOOA
        also mark messages and content parts with Anthropic ``cache_control`` prompt-caching
        hints. Neither carries anything an OpenAI-compatible model server needs, and the
        strict message schema would reject both.
        """
        if not isinstance(value, dict) or not isinstance(value.get("messages"), list):
            return value
        # Copy only when some message carries a hint, so a clean request is not rebuilt.
        if not any(
            isinstance(message, dict)
            and (
                "provider_specific_fields" in message
                or "cache_control" in message
                or (
                    isinstance(message.get("content"), list)
                    and any(isinstance(part, dict) and "cache_control" in part for part in message["content"])
                )
            )
            for message in value["messages"]
        ):
            return value
        value = value.copy()
        messages = []
        for message in value["messages"]:
            if isinstance(message, dict):
                message = {k: v for k, v in message.items() if k not in ("provider_specific_fields", "cache_control")}
                if isinstance(message.get("content"), list):
                    message["content"] = [
                        {k: v for k, v in part.items() if k != "cache_control"} if isinstance(part, dict) else part
                        for part in message["content"]
                    ]
            messages.append(message)
        value["messages"] = messages
        return value

    @field_validator("messages")
    @classmethod
    def order_parallel_video_results(
        cls, messages: list[NeMoGymChatCompletionMessageParam]
    ) -> list[NeMoGymChatCompletionMessageParam]:
        """Templates can identify parallel results by position even when tools finish out of order."""
        for i, message in enumerate(messages):
            calls = message.get("tool_calls") if message["role"] == "assistant" else None
            if not calls:
                continue
            end = i + 1
            while end < len(messages) and messages[end]["role"] == "tool":
                end += 1
            results = messages[i + 1 : end]
            if not any(
                isinstance(result["content"], list) and any(part["type"] == "video_url" for part in result["content"])
                for result in results
            ):
                continue
            order = {call["id"]: index for index, call in enumerate(calls)}
            ids = [result["tool_call_id"] for result in results]
            if len(order) != len(calls) or len(set(ids)) != len(ids) or any(call_id not in order for call_id in ids):
                raise ValueError("Parallel video tool results must reference distinct declared tool calls")
            messages[i + 1 : end] = sorted(results, key=lambda result: order[result["tool_call_id"]])
        return messages

    messages: List[NeMoGymChatCompletionMessageParam]
    model: Optional[Union[str, ChatModel]] = None
    audio: Optional[ChatCompletionAudioParam] = None
    frequency_penalty: Optional[float] = None
    logit_bias: Optional[Dict[str, int]] = None
    logprobs: Optional[bool] = None
    max_completion_tokens: Optional[int] = None
    max_tokens: Optional[int] = None
    metadata: Optional[Metadata] = None
    moderation: Optional[ChatCompletionModeration] = None
    modalities: Optional[List[Literal["text", "audio"]]] = None
    n: Optional[int] = None
    parallel_tool_calls: bool = True  # OpenAI default
    prediction: Optional[NeMoGymChatCompletionPredictionContentParam] = None
    presence_penalty: Optional[float] = None
    prompt_cache_key: Optional[str] = None
    prompt_cache_retention: Optional[Literal["in_memory", "24h"]] = None
    prompt_cache_options: Optional[ChatPromptCacheOptions] = None
    reasoning_effort: Optional[ReasoningEffort] = None
    response_format: Optional[ResponseFormat] = None
    seed: Optional[int] = None
    safety_identifier: Optional[str] = None
    service_tier: Optional[Literal["auto", "default", "flex", "scale", "priority"]] = None
    stop: Union[Optional[str], List[str], None] = None
    store: Optional[bool] = None
    stream_options: Optional[ChatCompletionStreamOptionsParam] = None
    temperature: Optional[float] = None
    tool_choice: Optional[NeMoGymChatCompletionToolChoiceOptionParam] = None
    tools: Optional[List[NeMoGymChatCompletionToolUnionParam]] = None
    top_logprobs: Optional[int] = None
    top_p: Optional[float] = None
    user: Optional[str] = None
    verbosity: Optional[Literal["low", "medium", "high"]] = None
    web_search_options: Optional[WebSearchOptions] = None
    stream: Optional[Literal[False]] = None

    # Provider extensions that OpenAI-SDK clients send as top-level fields (the SDK
    # flattens ``extra_body`` into the request body). They are typed (rather than
    # allowed as arbitrary extras) so the strict schema still rejects typos:
    # - ``chat_template_kwargs``: vLLM per-request template variables (e.g.
    #   ``enable_thinking``). vllm_model merges them over its configured baseline
    #   and below per-request metadata overrides only when
    #   ``forward_request_chat_template_kwargs`` is set, and drops them otherwise.
    # - ``thinking`` / ``output_config``: Anthropic's reasoning request fields
    #   (e.g. ``{"type": "adaptive"}`` / ``{"effort": "high"}``), accepted by
    #   OpenAI-compatible gateways that front Claude. Kept as open mappings so they
    #   are not forced through an SDK type that requires ``budget_tokens``.
    chat_template_kwargs: Optional[Dict[str, Any]] = None
    thinking: Optional[Dict[str, Any]] = None
    output_config: Optional[Dict[str, Any]] = None

    # Accepted and dropped (see ``CHAT_REQUEST_IGNORED_CLIENT_FIELDS``):
    # - ``aws_region_name``: included (default null) in the pinned OpenHands fork's
    #   direct NeMo Gym client kwargs, without passing through litellm.
    # Do not type-check an ignored value: streaming ingress already dropped any value.
    aws_region_name: object = Field(default=None, exclude=True)

    # Disallow deprecated args
    # function_call: FunctionCall
    # functions: Iterable[Function]


# The dispatch and checkpoint gate share this exact liveness-only SSE frame.
SSE_KEEPALIVE = b": keep-alive\n\n"


########################################
# Clients
########################################
