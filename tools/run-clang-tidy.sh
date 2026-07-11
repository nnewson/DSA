#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 || $# -gt 2 ]]; then
  echo "usage: $0 <cpp-project-dir> [build-dir]" >&2
  exit 2
fi

project_dir="$1"
build_dir="${2:-build}"
repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

if command -v clang-tidy-22 >/dev/null 2>&1; then
  clang_tidy="clang-tidy-22"
elif command -v clang-tidy >/dev/null 2>&1; then
  clang_tidy="clang-tidy"
elif [[ -x /opt/homebrew/opt/llvm/bin/clang-tidy ]]; then
  clang_tidy="/opt/homebrew/opt/llvm/bin/clang-tidy"
else
  echo "clang-tidy not found. Install LLVM or add clang-tidy to PATH." >&2
  exit 127
fi

extra_args=()
if [[ "$(uname -s)" == "Darwin" ]] && command -v xcrun >/dev/null 2>&1; then
  sdk_path="$(xcrun --show-sdk-path)"
  extra_args+=(--extra-arg=-isysroot --extra-arg="${sdk_path}")
fi

cd "${repo_root}/${project_dir}"

find tests -type f \( -name '*.cpp' -o -name '*.cxx' \) -print0 \
  | xargs -0 "${clang_tidy}" -p "${build_dir}" --config-file "${repo_root}/.clang-tidy" "${extra_args[@]}"
