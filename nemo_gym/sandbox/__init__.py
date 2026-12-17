# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Public sandbox API for NeMo Gym."""

from nemo_gym.sandbox.adapters.docker_compose import AsyncSandboxCompose
from nemo_gym.sandbox.api import STOP_TIMEOUT_S, AsyncSandbox, AsyncSandboxSidecar, Sandbox, SandboxPty
from nemo_gym.sandbox.config import (
    resolve_provider_config,
    resolve_provider_metadata,
    resolve_provider_volume_sources,
)
from nemo_gym.sandbox.providers import (
    ConnectableProvider,
    ExecResult,
    NetworkRule,
    SandboxCapabilities,
    SandboxCreateError,
    SandboxCreateVerificationError,
    SandboxEndpoint,
    SandboxExecArgvUnsupportedError,
    SandboxExecResult,
    SandboxHandle,
    SandboxProvider,
    SandboxPtyError,
    SandboxPtySession,
    SandboxPtySpec,
    SandboxResources,
    SandboxSidecarSpec,
    SandboxSnapshotError,
    SandboxSnapshotFailedError,
    SandboxSnapshotInfo,
    SandboxSnapshotInUseError,
    SandboxSnapshotNotFoundError,
    SandboxSpec,
    SandboxStatus,
    SnapshotContent,
    SupportsSandboxCheckpointPolling,
    SupportsSandboxEndpoint,
    SupportsSandboxExecArgv,
    SupportsSandboxExecScopedProcesses,
    SupportsSandboxNetwork,
    SupportsSandboxNetworkRules,
    SupportsSandboxParkedPolling,
    SupportsSandboxPauseResume,
    SupportsSandboxPortForwarding,
    SupportsSandboxPty,
    SupportsSandboxPtyAttach,
    SupportsSandboxRuntimeRequirements,
    SupportsSandboxSharedStorage,
    SupportsSandboxSidecars,
    SupportsSandboxSidecarUpload,
    SupportsSandboxSnapshot,
    SupportsSandboxToolSidecarAttestation,
    clamp_resource_requests,
    create_provider,
    get_provider_class,
    list_providers,
    provider_capabilities,
    register_provider,
)
from nemo_gym.sandbox.utils import rewrite_image


__all__ = [
    "Sandbox",
    "AsyncSandbox",
    "STOP_TIMEOUT_S",
    "AsyncSandboxCompose",
    "AsyncSandboxSidecar",
    "ConnectableProvider",
    "ExecResult",
    "SandboxCreateError",
    "SandboxCreateVerificationError",
    "SandboxEndpoint",
    "SandboxExecArgvUnsupportedError",
    "SandboxExecResult",
    "SandboxHandle",
    "SandboxProvider",
    "SandboxPty",
    "SandboxPtyError",
    "SandboxPtySession",
    "SandboxPtySpec",
    "SandboxResources",
    "SandboxSidecarSpec",
    "SandboxSnapshotError",
    "SandboxSnapshotFailedError",
    "SandboxCapabilities",
    "SandboxSnapshotInfo",
    "SnapshotContent",
    "provider_capabilities",
    "SandboxSnapshotInUseError",
    "SandboxSnapshotNotFoundError",
    "SandboxSpec",
    "SandboxStatus",
    "SupportsSandboxCheckpointPolling",
    "SupportsSandboxEndpoint",
    "SupportsSandboxExecArgv",
    "SupportsSandboxExecScopedProcesses",
    "SupportsSandboxNetwork",
    "SupportsSandboxParkedPolling",
    "SupportsSandboxPauseResume",
    "SupportsSandboxPortForwarding",
    "SupportsSandboxRuntimeRequirements",
    "SupportsSandboxSharedStorage",
    "SupportsSandboxSidecarUpload",
    "SupportsSandboxSidecars",
    "SupportsSandboxSnapshot",
    "SupportsSandboxToolSidecarAttestation",
    "NetworkRule",
    "SupportsSandboxNetworkRules",
    "SupportsSandboxPty",
    "SupportsSandboxPtyAttach",
    "create_provider",
    "get_provider_class",
    "list_providers",
    "register_provider",
    "resolve_provider_config",
    "resolve_provider_metadata",
    "resolve_provider_volume_sources",
    "rewrite_image",
    "clamp_resource_requests",
]

# Public API
from typing import TYPE_CHECKING

from nemo_gym._public_api import lazy_exports


if TYPE_CHECKING:
    from nemo_gym.sandbox.access import DirectSandboxConnection, SandboxAccess
    from nemo_gym.sandbox.borrowing import BorrowedSandbox, BorrowedSandboxError, borrow
    from nemo_gym.sandbox.compose_config import (
        adapt_non_root_sidecars,
        deployment_platform,
        document_volume_sources,
        opensandbox_shm_labels,
        resolve_compose,
        sandbox_platform,
    )
    from nemo_gym.sandbox.compose_fields import service_gpus, service_resources
    from nemo_gym.sandbox.config import NetworkRuleOptions, SandboxConfig
    from nemo_gym.sandbox.failures import sandbox_failure
    from nemo_gym.sandbox.harness_config import HarnessSandboxConfig
    from nemo_gym.sandbox.providers.apptainer.provider import ApptainerProvider
    from nemo_gym.sandbox.providers.base import (
        ORPHAN_REAP_TIMEOUT_S,
        PLACEMENT_GROUP_KEY,
        sandbox_credentials_rejected,
        sandbox_request_rejected,
    )
    from nemo_gym.sandbox.providers.docker.provider import DockerCreateConfig, DockerProvider
    from nemo_gym.sandbox.providers.e2b.provider import E2BProvider
    from nemo_gym.sandbox.providers.local.provider import LocalProvider
    from nemo_gym.sandbox.providers.opensandbox.provider import OpenSandboxProvider
    from nemo_gym.sandbox.python_runtime import (
        SandboxPlatform,
        SandboxPythonRuntime,
        SandboxRuntimeInstallError,
        probe_sandbox_platform,
    )
    from nemo_gym.sandbox.transfer import (
        TRANSFER_USER,
        SandboxProbeError,
        SandboxTransferError,
        SandboxUnavailableError,
        download_dir,
        download_path,
        exec_as_root,
        remote_kind,
        upload_archive,
        upload_dir,
        upload_path,
    )
    from nemo_gym.sandbox.utils import (
        CPU_CAP_ENV_VARS,
        MEDIA_DIRECTORY,
        cpu_cap_env,
        download_bytes,
        media_path,
        read_text,
        stage_media,
        upload_bytes,
        upload_text,
    )


# What code outside the library, such as servers, imports from this package. Each name's submodule loads
# on first use. Code inside nemo_gym imports the submodules directly.
_PUBLIC_API = {
    "PLACEMENT_GROUP_KEY": "providers.base",
    "ApptainerProvider": "providers.apptainer.provider",
    "BorrowedSandbox": "borrowing",
    "BorrowedSandboxError": "borrowing",
    "CPU_CAP_ENV_VARS": "utils",
    "DirectSandboxConnection": "access",
    "DockerCreateConfig": "providers.docker.provider",
    "DockerProvider": "providers.docker.provider",
    "E2BProvider": "providers.e2b.provider",
    "LocalProvider": "providers.local.provider",
    "MEDIA_DIRECTORY": "utils",
    "ORPHAN_REAP_TIMEOUT_S": "providers.base",
    "OpenSandboxProvider": "providers.opensandbox.provider",
    "NetworkRuleOptions": "config",
    "SandboxAccess": "access",
    "HarnessSandboxConfig": "harness_config",
    "SandboxConfig": "config",
    "SandboxPlatform": "python_runtime",
    "SandboxProbeError": "transfer",
    "SandboxPythonRuntime": "python_runtime",
    "SandboxRuntimeInstallError": "python_runtime",
    "SandboxTransferError": "transfer",
    "SandboxUnavailableError": "transfer",
    "TRANSFER_USER": "transfer",
    "adapt_non_root_sidecars": "compose_config",
    "borrow": "borrowing",
    "cpu_cap_env": "utils",
    "deployment_platform": "compose_config",
    "document_volume_sources": "compose_config",
    "download_bytes": "utils",
    "download_dir": "transfer",
    "download_path": "transfer",
    "exec_as_root": "transfer",
    "media_path": "utils",
    "opensandbox_shm_labels": "compose_config",
    "probe_sandbox_platform": "python_runtime",
    "read_text": "utils",
    "remote_kind": "transfer",
    "resolve_compose": "compose_config",
    "sandbox_credentials_rejected": "providers.base",
    "sandbox_request_rejected": "providers.base",
    "sandbox_failure": "failures",
    "sandbox_platform": "compose_config",
    "service_gpus": "compose_fields",
    "service_resources": "compose_fields",
    "stage_media": "utils",
    "upload_archive": "transfer",
    "upload_bytes": "utils",
    "upload_dir": "transfer",
    "upload_path": "transfer",
    "upload_text": "utils",
}
__getattr__, __dir__ = lazy_exports(__name__, _PUBLIC_API)
__all__ = sorted({*__all__, *_PUBLIC_API})
