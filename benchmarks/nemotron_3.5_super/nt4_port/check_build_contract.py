# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Validate NT4 build prerequisites without opening a checkpoint or starting serving.

Run with the serving interpreter. --gpu compiles/runs small synthetic kernels and
a four-rank NCCL collective. --source-root audits the frozen local Git objects;
--native-repo can name a temporary repository containing the release-wheel commit.
The JSON report describes prerequisites only, not completion of the model port.
"""

import argparse
import ctypes
import hashlib
import importlib.metadata
import inspect
import json
import re
import subprocess
import sys
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def git(repo: Path, *args: str) -> str:
    return subprocess.check_output(["git", "-C", str(repo), *args], text=True, stderr=subprocess.PIPE).strip()


def check_sources(contract: dict, root: Path, native_repo: Path | None) -> dict:
    revisions = {}
    for source in [*contract["sources"].values(), *contract["donors"]]:
        repo, commit = root / source["directory"], source["commit"]
        require(git(repo, "rev-parse", f"{commit}^{{commit}}") == commit, f"Missing source commit: {repo} {commit}")
        revisions[f"{source['directory']}@{commit}"] = "available"
    recipe = contract["feature_recipe"]
    content = (root / "Gym" / recipe["path"]).read_bytes()
    require(
        hashlib.sha256(content).hexdigest() == recipe["sha256"], "Super 3.5 feature recipe changed since source freeze"
    )
    repo = native_repo or root / "vllm"
    base, head = contract["native_wheel"]["commit"], contract["sources"]["vllm"]["commit"]
    changed = git(repo, "diff", "--name-only", base, head, "--").splitlines()
    allowed = re.compile(r"(\.(py|txt|yaml)$|^rust/|^rust-toolchain\.toml$|^tools/build_rust\.sh$|^docs/.*\.md$)")
    unsupported = [name for name in changed if not allowed.search(name)]
    require(not unsupported, f"Source build required; native-wheel-incompatible files: {unsupported}")
    return {
        "revisions": revisions,
        "native_base": base,
        "changed_files": changed,
        "unsupported_native_changes": unsupported,
    }


def check_runtime(contract: dict) -> dict:
    from packaging.requirements import Requirement

    packages = {}
    for value in contract["runtime_requirements"] + contract["installed_requirements"]:
        req = Requirement(value)
        installed = importlib.metadata.version(req.name)
        require(req.specifier.contains(installed, prereleases=True), f"Expected {value}, installed {installed}")
        packages[req.name] = installed

    import flashinfer
    import torch
    import vllm
    from flash_attn.cute.interface import _flash_attn_fwd
    from flashinfer.version import __git_commit__ as flashinfer_commit
    from nccl.bindings import nccl
    from vllm import _custom_ops
    from vllm.distributed.device_communicators.pynccl_wrapper import NCCLLibrary

    parameters = inspect.signature(_flash_attn_fwd).parameters
    require(
        flashinfer_commit == contract["sources"]["flashinfer"]["commit"],
        f"FlashInfer source mismatch: {flashinfer_commit}",
    )
    required = {
        "page_table",
        "seqused_k",
        "cu_seqlens_q",
        "max_seqlen_q",
        "mask_mod",
        "aux_tensors",
        "v_descale",
        "out",
    }
    require(required <= parameters.keys(), f"FA4 missing SDSA arguments: {required - parameters.keys()}")
    for name in ("scaled_fp4_quant", "reshape_and_cache_flash", "top_k_per_row_prefill"):
        require(callable(getattr(_custom_ops, name, None)), f"vLLM wrapper missing: {name}")
    require(torch.version.cuda == contract["cuda"], f"Wrong PyTorch CUDA build: {torch.version.cuda}")
    library = ctypes.CDLL(str(Path(torch.__file__).parent / "lib/libtorch_cuda.so"))
    get_version = library.ncclGetVersion
    get_version.argtypes = [ctypes.POINTER(ctypes.c_int)]
    get_version.restype = ctypes.c_int
    version = ctypes.c_int()
    require(get_version(ctypes.byref(version)) == 0, "PyTorch NCCL runtime query failed")
    loaded = {"torch": version.value, "vllm": NCCLLibrary().ncclGetRawVersion(), "nccl4py": nccl.get_version()}
    require(all(v == contract["nccl_runtime"] for v in loaded.values()), f"NCCL runtime mismatch: {loaded}")
    return {
        "packages": packages,
        "cuda": torch.version.cuda,
        "nccl_loaded": loaded,
        "module_paths": {"torch": torch.__file__, "vllm": vllm.__file__, "flashinfer": flashinfer.__file__},
        "fa4_sdsa_signature": "compatible",
        "flashinfer_commit": flashinfer_commit,
    }


def collective_worker(rank: int, world_size: int, rendezvous: str) -> None:
    import torch
    import torch.distributed as dist

    torch.cuda.set_device(rank)
    try:
        dist.init_process_group(
            "nccl", init_method=rendezvous, rank=rank, world_size=world_size, timeout=timedelta(seconds=120)
        )
        value = torch.tensor([rank + 1.0], device=f"cuda:{rank}")
        dist.all_reduce(value)
        torch.testing.assert_close(value.cpu(), torch.tensor([world_size * (world_size + 1) / 2]))
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def check_gpu(contract: dict) -> dict:
    import torch
    import torch.multiprocessing as mp
    from flash_attn.cute.interface import _flash_attn_fwd
    from vllm import _custom_ops

    require(torch.cuda.device_count() == contract["gpu_count"], "GPU check requires the four-GPU test allocation")
    devices = []
    for i in range(torch.cuda.device_count()):
        capability = list(torch.cuda.get_device_capability(i))
        require(capability == contract["compute_capability"], f"GPU {i} has unexpected capability {capability}")
        devices.append({"name": torch.cuda.get_device_name(i), "capability": capability})

    torch.manual_seed(17)
    x = torch.randn(128, 1536, dtype=torch.bfloat16, device="cuda")
    packed, scales = _custom_ops.scaled_fp4_quant(x, (6 * 448) / x.float().abs().amax())
    require(packed.dtype == torch.uint8 and packed.shape == (128, 768), "Unexpected packed NVFP4 weight layout")
    require(torch.isfinite(scales.float()).all().item(), "Nonfinite NVFP4 block scales")

    # Same FP8 MQA head dimension and paged private API used by the SDSA core.
    q = torch.randn(1, 32, 256, device="cuda", dtype=torch.bfloat16).to(torch.float8_e4m3fn)
    k = torch.randn(128, 1, 1, 256, device="cuda", dtype=torch.bfloat16).to(torch.float8_e4m3fn)
    v = torch.randn_like(k, dtype=torch.bfloat16).to(torch.float8_e4m3fn)
    pages = torch.arange(128, device="cuda", dtype=torch.int32).view(1, 128)
    lengths = torch.tensor([128], device="cuda", dtype=torch.int32)
    out = torch.empty(1, 32, 256, dtype=torch.bfloat16, device="cuda")
    _flash_attn_fwd(q[:, None], k, v, page_table=pages, seqused_k=lengths, softmax_scale=1 / 16, out=out[:, None])
    scores = torch.einsum("qhd,khd->hqk", q.float(), k[:, 0].float().expand(-1, 32, -1)) / 16
    expected = torch.einsum("hqk,khd->qhd", scores.softmax(-1), v[:, 0].float().expand(-1, 32, -1))
    torch.testing.assert_close(out.float(), expected, atol=0.02, rtol=0.02)
    torch.cuda.synchronize()
    with TemporaryDirectory(prefix="nt4-nccl-") as directory:
        mp.spawn(
            collective_worker, args=(len(devices), f"file://{directory}/rendezvous"), nprocs=len(devices), join=True
        )
    return {
        "devices": devices,
        "nvfp4_native_quantization": "passed",
        "fa4_fp8_paged_mqa": "passed",
        "nccl_all_reduce": "passed",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contract", type=Path, default=Path(__file__).with_name("build_contract.json"))
    parser.add_argument(
        "--source-root", type=Path, help="Directory containing Gym, vllm, flashinfer, router and Mooncake"
    )
    parser.add_argument(
        "--native-repo", type=Path, help="Git repository containing both vLLM source and release commits"
    )
    parser.add_argument(
        "--runtime", action="store_true", help="Check packages, native API imports, FA4 and loaded NCCL"
    )
    parser.add_argument(
        "--gpu", action="store_true", help="Also execute synthetic kernels and four-rank NCCL; implies --runtime"
    )
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    if not (args.source_root or args.runtime or args.gpu):
        parser.error("Select --source-root, --runtime or --gpu")
    contract = json.loads(args.contract.read_text())
    report = {
        "scope": contract["scope"],
        "contract_sha256": hashlib.sha256(args.contract.read_bytes()).hexdigest(),
        "python": sys.version,
        "status": "failed",
    }
    try:
        if args.source_root:
            report["sources"] = check_sources(contract, args.source_root, args.native_repo)
        if args.runtime or args.gpu:
            report["runtime"] = check_runtime(contract)
        if args.gpu:
            report["gpu"] = check_gpu(contract)
        report["status"] = "passed"
    except Exception as error:
        report["error"] = f"{type(error).__name__}: {error}"
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Build contract {report['status']}: {args.report}", flush=True)
    if "error" in report:
        print(report["error"], file=sys.stderr, flush=True)
    return int(report["status"] != "passed")


if __name__ == "__main__":
    raise SystemExit(main())
