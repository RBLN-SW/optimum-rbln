#!/usr/bin/env bash
# bc-steps.sh {--latest|--all}
#
# Emits the backward-compatibility steps for `buildkite-agent pipeline upload`.
# Each release under BC_BASE_PATH holds the artifacts that release compiled
# (written by the tag build, .buildkite/bc-compile.yml); a step reloads them with
# the current code.
#
# The load uses a dummy device, so no NPU is involved -- but creating the runtime
# still dlopens librbln-thunk.so, and a CPU pod has no UMD of its own (build #29
# failed every model with "Failed to load the RBLN Thunk library"), hence UMD_PATH.
# The llm step asks for far more memory than the others, matching the 128GB runner
# it replaces.
#
# --latest is what a PR runs (the newest release only), --all is the nightly.
#
# Releases older than the one .github/version.yaml pins for the mode
# (bc_pr_oldest_release, bc_nightly_oldest_release) are not reloaded: a release
# that removes deprecations stops loading older artifacts, as 0.13.0 does for
# every Qwen3.5 compiled with its GatedDeltaNet in the graph. With no release
# left, one step still runs, since "[OB] Optimum-RBLN BC" is a required check.
set -euo pipefail

mode="${1:?usage: bc-steps.sh --latest|--all}"
case "$mode" in
  --latest) key=bc_pr_oldest_release ;;
  --all)    key=bc_nightly_oldest_release ;;
  *)        echo "unknown mode: $mode" >&2; exit 2 ;;
esac
: "${BC_BASE_PATH:?not set}"
[ -d "$BC_BASE_PATH" ] || { echo "BC_BASE_PATH not found: $BC_BASE_PATH" >&2; exit 1; }

# The upload step checks out .github for this file.
versions=.github/version.yaml
[ -f "$versions" ] || { echo "$versions not found" >&2; exit 1; }
oldest=$(grep "^$key:" "$versions" | cut -d ':' -f2 | tr -d ' ' || true)
# sort -V puts "0.13.0" before every "v..." directory, which would keep them all.
[[ "$oldest" =~ ^v[0-9]+(\.[0-9]+)*$ ]] \
  || { echo "$key in $versions must look like v0.13.0, got: '$oldest'" >&2; exit 1; }

# Directory names encode the tag with underscores (v0_11_2); sort -V on the
# decoded form picks the newest release the same way the GHA workflow does.
dirs=$(find "$BC_BASE_PATH" -maxdepth 1 -mindepth 1 -type d -not -name '.*' -printf '%f\n' | tr '_' '.' | sort -V)
[ -n "$dirs" ] || { echo "no release directories under $BC_BASE_PATH" >&2; exit 1; }
dirs=$(printf '%s\n' "$dirs" | while read -r d; do
  [ "$(printf '%s\n%s\n' "$oldest" "$d" | sort -V | head -1)" = "$oldest" ] && echo "$d"
done || true)
if [ "$mode" = --latest ]; then
  tags=$(printf '%s\n' "$dirs" | tail -1)
else
  tags="$dirs"
fi

cat <<'EOF'
notify:
  - github_commit_status:
      context: "[OB] Optimum-RBLN BC"
EOF
echo "steps:"
if [ -z "$tags" ]; then
  cat <<EOF
  - label: ":rewind: BC (no release since $oldest)"
    key: "bc-none"
    checkout:
      sparse:
        paths:
          - scripts
    command: "echo 'No release from $oldest on under BC_BASE_PATH; nothing to reload.'"
EOF
fi
for tag in $tags; do
  encoded="${tag//./_}"
  for suite in transformers diffusers llm; do
    # llm answers to [skip-llms], the others to their own name.
    case "$suite" in llm) skip="skip-llms" ;; *) skip="skip-$suite" ;; esac
    if [ "$suite" = llm ]; then memory="128Gi"; else memory="32Gi"; fi
    cat <<EOF
  - label: ":rewind: BC $tag $suite"
    key: "bc-${encoded}-${suite}"
    if: build.message !~ /\[${skip}\]/
    image: "\${DEVTOOLS_DOCKER_IMAGE}"
    resources:
      cpu:
        requests: "4"
        limits: "4"
      memory:
        requests: "$memory"
        limits: "$memory"
    secrets:
      UV_INDEX_REBELLIONS_USERNAME: REBEL_SW_DEV_USERNAME
      UV_INDEX_REBELLIONS_PASSWORD: REBEL_SW_DEV_PASSWORD
      HF_TOKEN: HF_TOKEN
      HF_HOME: HF_HOME
    env:
      LD_LIBRARY_PATH: "\${UMD_PATH}"
      OPTIMUM_RBLN_TEST_LEVEL: "full"
      REUSE_ARTIFACTS_PATH: "$BC_BASE_PATH/$encoded"
    timeout_in_minutes: 60
    artifact_paths: "junit-*.xml"
    command:
      - "bash scripts/ci/sync.sh"
      - "bash scripts/ci/run-suite.sh $suite"
EOF
  done
done
