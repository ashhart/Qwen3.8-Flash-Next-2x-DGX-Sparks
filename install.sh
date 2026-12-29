#!/usr/bin/env bash
# Run on the head. The checkout stays in the working directory for later commands.
set -euo pipefail
install_pair() {
    if [[ $# -eq 0 ]]; then
        echo 'Usage: bash install.sh user@worker-cx7-ip [--peer IPv4] [--models /path]' >&2
        return 2
    fi
    if ! command -v git >/dev/null || ! command -v python3 >/dev/null; then
        echo 'Install git and Python 3.10 or later on the head first' >&2
        return 2
    fi
    if [[ -e qwen-sparks ]]; then
        echo 'qwen-sparks already exists. From your verified checkout, run ./qwen up WORKER to resume.' >&2
        return 2
    fi
    git clone --depth 1 --branch v1.1.0 https://github.com/ashhart/Qwen3.8-Flash-Next-2x-DGX-Sparks.git qwen-sparks
    cd qwen-sparks
    exec ./qwen up "$@" </dev/null
}
install_pair "$@"
