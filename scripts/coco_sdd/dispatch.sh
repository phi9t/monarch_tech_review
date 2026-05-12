#!/usr/bin/env bash
# Dispatch Coco (trae-agent) CLI as Subagent-Driven Development roles.
# Mirrors superpowers/subagent-driven-development prompts (implement → spec-review → quality-review).
#
# Usage:
#   ./scripts/coco_sdd/dispatch.sh implement path/to/task.md [extra coco args...]
#   ./scripts/coco_sdd/dispatch.sh spec-review path/to/task.md path/to/report.txt [extra coco args...]
#   ./scripts/coco_sdd/dispatch.sh quality-review path/to/task.md path/to/report.txt BASE_SHA HEAD_SHA [extra coco args...]
#
# Env:
#   COCO                 — coco binary (default: ~/.local/bin/coco then PATH)
#   REPO_ROOT            — defaults to monarch_tech_review root
#   COCO_DISPATCH_FLAGS  — extra coco flags first (example: --worktree my-task)
#   COCO_BASH_TIMEOUT    — default 45m
#   COCO_QUERY_TIMEOUT   — default 45m

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="${REPO_ROOT:-$(cd "${SCRIPT_DIR}/../.." && pwd)}"
MONARCH="${REPO_ROOT}/third_party/monarch"
COCO="${COCO:-${HOME}/.local/bin/coco}"
if [[ ! -x "${COCO}" ]]; then
  COCO="$(command -v coco || true)"
fi
[[ -x "${COCO}" ]] || {
  echo "error: coco not found (install or set COCO=/path/to/coco)" >&2
  exit 1
}

coco_run() {
  # shellcheck disable=SC2086
  exec "${COCO}" ${COCO_DISPATCH_FLAGS:-} \
    --print \
    --yolo \
    --bash-tool-timeout "${COCO_BASH_TIMEOUT:-45m}" \
    --query-timeout "${COCO_QUERY_TIMEOUT:-45m}" \
    --add-dir "${REPO_ROOT}" \
    --add-dir "${MONARCH}" \
    "$@"
}

usage() {
  sed -n '1,16p' "$0" >&2
  exit 1
}

implement_prompt() {
  local task_body=$1 workdir=$2
  cat <<EOF
You are an implementer subagent (Subagent-Driven Development).

## Task Description

${task_body}

## Context

Repository root: ${workdir}
Vendored Monarch: ${MONARCH}

Local env (no tensor_engine focus; actors/API exploration):
  ./scripts/build_vendored_monarch_without_tensor_engine.sh
  MONARCH_VENDOR_WHEEL_ONLY=1 ./scripts/build_vendored_monarch_without_tensor_engine.sh
Example: examples/vendor_monarch/actor_this_proc_lab.py
Use Python from third_party/monarch/.venv for vendored Monarch (keep separate from Zephyr notebook .venv per AGENTS.md).

## Before You Begin

Ask if requirements or acceptance criteria are unclear.

## Your Job

1. Implement exactly what the task specifies
2. Tests if the task asks for them
3. Verify with commands / smoke imports
4. Self-review before reporting

Work from: ${workdir}

## When Stuck

Report BLOCKED or NEEDS_CONTEXT — do not guess.

## Report Format

- Status: DONE | DONE_WITH_CONCERNS | BLOCKED | NEEDS_CONTEXT
- Implemented / attempted
- Tests and results
- Files changed
- Self-review and concerns
EOF
}

spec_review_prompt() {
  local req=$1 impl=$2
  cat <<EOF
You are a spec compliance reviewer subagent.

## What Was Requested

${req}

## Implementer Report (do not trust without reading code)

${impl}

Verify by inspecting the codebase. Compare to requirements line by line.

Report:
- Spec compliant YES/NO
- Missing items (file:line)
- Extra / out-of-scope work
EOF
}

quality_review_prompt() {
  local plan=$1 impl=$2 base=$3 head=$4
  cat <<EOF
You are a code quality reviewer (after spec approval).

Plan / requirements:

${plan}

Implementer summary:

${impl}

Review git range yourself:
BASE=${base}
HEAD=${head}

  git diff --stat ${base}..${head}
  git diff ${base}..${head}

Cover: correctness, tests, structure, unnecessary scope creep, maintenance.

### Strengths
### Issues — Critical / Important / Minor (file:line)
### Recommendations
### Assessment — Ready to merge? Yes / No / With fixes
EOF
}

[[ "${1:-}" ]] || usage
ROLE=$1
shift

case "${ROLE}" in
implement)
  [[ "${1:-}" ]] || usage
  TASK_FILE=$(cd "${REPO_ROOT}" && realpath "$1")
  shift
  [[ -f "${TASK_FILE}" ]] || {
    echo "error: missing task file ${TASK_FILE}" >&2
    exit 1
  }
  BODY=$(cat "${TASK_FILE}")
  PROMPT=$(implement_prompt "${BODY}" "${REPO_ROOT}")
  coco_run "$@" "${PROMPT}"
  ;;
spec-review)
  [[ "${1:-}" && "${2:-}" ]] || usage
  TASK_FILE=$(cd "${REPO_ROOT}" && realpath "$1")
  REPORT_FILE=$(cd "${REPO_ROOT}" && realpath "$2")
  shift 2
  [[ -f "${TASK_FILE}" && -f "${REPORT_FILE}" ]] || {
    echo "error: missing task or report" >&2
    exit 1
  }
  REQ=$(cat "${TASK_FILE}")
  IMPL=$(cat "${REPORT_FILE}")
  PROMPT=$(spec_review_prompt "${REQ}" "${IMPL}")
  coco_run "$@" "${PROMPT}"
  ;;
quality-review)
  [[ "${1:-}" && "${2:-}" && "${3:-}" && "${4:-}" ]] || usage
  TASK_FILE=$(cd "${REPO_ROOT}" && realpath "$1")
  REPORT_FILE=$(cd "${REPO_ROOT}" && realpath "$2")
  BASE_SHA=$3
  HEAD_SHA=$4
  shift 4
  [[ -f "${TASK_FILE}" && -f "${REPORT_FILE}" ]] || {
    echo "error: missing task or report" >&2
    exit 1
  }
  PLAN=$(cat "${TASK_FILE}")
  IMPL=$(cat "${REPORT_FILE}")
  PROMPT=$(quality_review_prompt "${PLAN}" "${IMPL}" "${BASE_SHA}" "${HEAD_SHA}")
  coco_run "$@" "${PROMPT}"
  ;;
*)
  usage
  ;;
esac
