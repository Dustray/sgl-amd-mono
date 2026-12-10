#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

root_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export PYTHONPATH="$root_dir${PYTHONPATH:+:$PYTHONPATH}"
export SGLANG_AMD_QWEN4_MONO=1
export SGLANG_AMD_FLASH_REPORT_DIR="${SGLANG_AMD_FLASH_REPORT_DIR:-$root_dir/monokernel_reports/qwen4_tp4}"
exec "$root_dir/launch_qwen4_native.sh" "$@"
