#!/bin/bash
# 
#SBATCH --output=slurm-logs/%j-%x.log
#SBATCH --job-name=gym-build_eval_container

set -euo pipefail

# Input arguments and validation
INPUT_CONTAINER=$INPUT_CONTAINER
OUTPUT_CONTAINER=$OUTPUT_CONTAINER
MOUNTS=$MOUNTS
GYM_CONFIG=$GYM_CONFIG
# Extra configs add environments; keep the base config last so its build settings win.
gym_config_args=()
while (( $# )); do
    if [[ $1 != --config || $# -lt 2 || -z $2 ]]; then
        echo 'Usage: build_eval_container.sh [--config PATH ...]; set GYM_CONFIG for the base config.' >&2
        exit 2
    fi
    gym_config_args+=(--config "$2")
    shift 2
done
gym_config_args+=(--config "$GYM_CONFIG")
# Preserve argument boundaries when embedding these arguments in the container's shell.
printf -v gym_config_args_escaped '%q ' "${gym_config_args[@]}"
# Benchmark data preparation only applies to configs that declare a `benchmark` dataset.
# Set to 1 for train-split configs (e.g. reward-profiling sweeps), where `gym eval prepare`
# would abort with "No benchmark config found".
SKIP_PREPARE=${SKIP_PREPARE:-0}
NEMO_GYM_GIT_URL=${NEMO_GYM_GIT_URL:-https://github.com/NVIDIA-NeMo/Gym}
NEMO_GYM_GIT_REF=${NEMO_GYM_GIT_REF:-main}
printf -v gym_git_url_escaped '%q' "$NEMO_GYM_GIT_URL"
printf -v gym_git_ref_escaped '%q' "$NEMO_GYM_GIT_REF"
TAU_2_MOUNT_BASE_GYM_DIR=${TAU_2_MOUNT_BASE_GYM_DIR:-""}


if [[ -n "$TAU_2_MOUNT_BASE_GYM_DIR" ]]; then
    MOUNTS="$MOUNTS,$TAU_2_MOUNT_BASE_GYM_DIR:$TAU_2_MOUNT_BASE_GYM_DIR"
fi

# pyxis --container-save exports the image when the step tears down, whatever the
# inner script exited with, and it overwrites whatever already sits at the target.
# So stage the build and publish only on success; otherwise a failed build silently
# replaces a good container with a broken one.
staged_container="$OUTPUT_CONTAINER.partial"
rm -f "$staged_container"
save_status=0

srun --nodes=1 --ntasks=1 \
    --container-image=$INPUT_CONTAINER \
    --container-mounts=$MOUNTS \
    --no-container-mount-home \
    --container-save="$staged_container" \
    bash -s <<INNER_BUILD || save_status=$?
set -xeuo pipefail

# Hardlink, not clone to save space
export UV_LINK_MODE=hardlink

python3 -m pip install --upgrade 'uv==0.13.8'
hash -r
uv --version

uv pip install --system fastokens==0.3.1

apt-get update
apt-get install -y --no-install-recommends \
    git
rm -rf /var/lib/apt/lists/*

cd /opt
# Python 3.13.14 is Gym main's Python version.
uv venv --allow-existing --python 3.13.14 Gym_venv
source Gym_venv/bin/activate

# We use this flow to support use cases where env.yaml, etc config files are mounted
# In these cases, git clone throws a non-empty directory error.
mkdir -p Gym
cd Gym
git init
if git remote get-url origin >/dev/null 2>&1; then
    git remote set-url origin $gym_git_url_escaped
else
    git remote add origin $gym_git_url_escaped
fi
git fetch origin $gym_git_ref_escaped
# An existing local branch can lag behind the fetched ref in a previously built image.
# Keep untracked files such as mounted env.yaml while selecting the fetched revision.
git checkout --detach FETCH_HEAD

uv sync --active --extra all
# TODO before merge: enable the inference-metrics extra in all and refresh component lockfiles,
# then remove this explicit install.
uv pip install --python /opt/Gym_venv/bin/python 'prometheus-client>=0.23.1'

########################################
# START Benchmark specific preparation
########################################

# See benchmarks/scicode/README.md
uv pip install gdown
# Google Drive rate-limits this download ("Too many users have viewed or downloaded this file recently"). That is
# fatal by default, because a container built without the data fails later, at SciCode runtime. A build that does not
# run SciCode (e.g. nl2repobench only) opts out with SKIP_SCICODE_DATA=1. A download that "succeeds" without leaving
# benchmarks/scicode/data/test_data.h5 (the path benchmarks/scicode/config.yaml reads) is a failure too.
# This text sits in an unquoted heredoc, so the outer shell expands any dollar-sign expression in it, comments
# included; it uses only the opt-out.
if ! gdown --folder "https://drive.google.com/drive/folders/1W5GZW6_bdiDAiipuFMqdUhvUaHIj6-pR" \
    -O benchmarks/scicode/data || [[ ! -s benchmarks/scicode/data/test_data.h5 ]]; then
    if [[ "${SKIP_SCICODE_DATA:-0}" == "1" ]]; then
        echo ">>> WARNING: scicode data download failed; continuing because SKIP_SCICODE_DATA=1" >&2
    else
        echo ">>> ERROR: scicode data download failed or left no benchmarks/scicode/data/test_data.h5. Retry later, or set SKIP_SCICODE_DATA=1 if this container will not run SciCode." >&2
        exit 1
    fi
fi

if [[ -n "$TAU_2_MOUNT_BASE_GYM_DIR" ]]; then
    echo "Copying Tau2 and Tau3 data from mounted Gym dir: $TAU_2_MOUNT_BASE_GYM_DIR"
    cp -r "$TAU_2_MOUNT_BASE_GYM_DIR/benchmarks/tau2/nemo_gym_data" benchmarks/tau2/nemo_gym_data
    cp -r "$TAU_2_MOUNT_BASE_GYM_DIR/responses_api_agents/tau2/tau2_data" responses_api_agents/tau2/tau2_data
fi

########################################
# END Benchmark specific preparation
########################################

if [[ "$SKIP_PREPARE" == "0" ]]; then
    gym eval prepare +num_prepare_benchmark_processes=4 $gym_config_args_escaped
else
    echo ">>> SKIP_PREPARE=1: skipping benchmark data preparation."
fi

# Install dependencies without initializing services that need runtime data or credentials.
gym env prefetch \
    $gym_config_args_escaped \
    ++uv_venv_dir=/opt/uv_venvs

echo ">>> Inner build complete. Container will now be packed into sqsh."
INNER_BUILD

if (( save_status != 0 )); then
    rm -f "$staged_container"
    echo "Build failed (exit $save_status). $OUTPUT_CONTAINER left untouched." >&2
    exit "$save_status"
fi
mv -f "$staged_container" "$OUTPUT_CONTAINER"
echo ">>> Published $OUTPUT_CONTAINER"
