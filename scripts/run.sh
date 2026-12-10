#!/usr/bin/env bash
# Compile a project's main.cpp + kernel.cu and run it.
# Usage: run [project_dir] [args for the binary...]   (default: current directory)
set -euo pipefail
dir="${1:-.}"; shift || true
cd "$dir"
mkdir -p build
nvcc -arch=sm_89 -O3 -o build/main main.cpp kernel.cu
./build/main "$@"
