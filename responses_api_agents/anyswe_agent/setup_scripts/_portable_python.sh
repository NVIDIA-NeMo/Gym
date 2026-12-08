#!/bin/bash
# Shared helper for a relocatable CPython under $DEPS_DIR.
set -euo pipefail

# Keep pip from satisfying deps from the host user site.
export PYTHONNOUSERSITE=1

PYTHON_VERSION="${PYTHON_VERSION:-3.13.18}"
PBS_RELEASE="${PBS_RELEASE:-20261026}"
# python-build-standalone target; defaults to the host architecture. Override ARCH to prepare a bundle for
# images of a different architecture.
if [ -z "${ARCH:-}" ]; then
    case "$(uname -m)" in
        x86_64) ARCH="x86_64-unknown-linux-gnu" ;;
        aarch64 | arm64) ARCH="aarch64-unknown-linux-gnu" ;;
        *) echo "unsupported portable python architecture: $(uname -m)" >&2; exit 1 ;;
    esac
fi

install_portable_python() {
    # Reuse the prefix only when a completed install of the requested build marked it; otherwise extract over it.
    local marker="$DEPS_DIR/.portable-python" build="${PYTHON_VERSION}+${PBS_RELEASE}-${ARCH}"
    if [ -x "$DEPS_DIR/bin/python3" ] && [ "$(cat "$marker" 2>/dev/null)" = "$build" ]; then
        echo "Portable python ${PYTHON_VERSION} already present at $DEPS_DIR/bin/python3"
        return 0
    fi
    local url="https://github.com/astral-sh/python-build-standalone/releases/download/${PBS_RELEASE}/cpython-${PYTHON_VERSION}+${PBS_RELEASE}-${ARCH}-install_only.tar.gz"
    echo "Downloading portable python: $url"
    # Tarball extracts to python/{bin,lib}.
    rm -f "$marker"
    curl -fsSL "$url" | tar xz -C "$DEPS_DIR" --strip-components=1 || return 1
    echo "$build" > "$marker"
    if portable_python_can_run; then
        install_python_packages --upgrade pip
    fi
}

portable_python_can_run() {
    "$DEPS_DIR/bin/python3" -c "" >/dev/null 2>&1
}

install_python_packages() {
    if portable_python_can_run; then
        "$DEPS_DIR/bin/python3" -m pip install "$@"
        return
    fi
    command -v uv >/dev/null || { echo "uv is required to prepare a cross-platform runtime" >&2; return 1; }
    uv pip install \
        --prefix "$DEPS_DIR" \
        --python-version "$PYTHON_VERSION" \
        --python-platform "$ARCH" \
        "$@"
}

install_nemo_gym_deps() {
    echo "Installing NeMo-Gym deps from $NEMO_GYM_ROOT"
    install_python_packages "$NEMO_GYM_ROOT"
    # A same-version install from a local path can be treated as already satisfied, so a rebuild would keep a
    # stale nemo_gym. Reinstall the package itself from the current checkout (its dependencies stay as installed).
    if portable_python_can_run; then
        install_python_packages --no-deps --force-reinstall "$NEMO_GYM_ROOT"
    else
        install_python_packages --no-deps --reinstall "$NEMO_GYM_ROOT"
    fi
}
