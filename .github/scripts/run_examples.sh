#!/usr/bin/env bash
# Execute example notebooks with papermill, injecting the fast sampling sizes of examples/fast_params.yaml into each
# notebook's `parameters` cell. Every notebook runs, even after a failure; the script exits 1 if any of them raised.
#
# Usage (from the repo root, with bunobee, papermill and ipykernel installed):
#
#     .github/scripts/run_examples.sh                    # every tracked notebook under examples/
#     .github/scripts/run_examples.sh examples/00_start_here
#     .github/scripts/run_examples.sh examples/_template.ipynb
#
# Arguments are notebooks or directories; a directory runs the tracked notebooks under it. Executed copies go to
# $OUTPUT_DIR (default: a temporary directory) so the committed notebooks stay stripped.
set -uo pipefail

params="${PARAMS_FILE:-examples/fast_params.yaml}"
out_dir="${OUTPUT_DIR:-$(mktemp -d)}"
mkdir -p "$out_dir"

if [ "$#" -eq 0 ]; then
  set -- examples
fi

notebooks=()
for target in "$@"; do
  if [ -d "$target" ]; then
    while IFS= read -r nb; do
      notebooks+=("$nb")
    done < <(git ls-files -- "${target%/}/*.ipynb")
  elif [ -f "$target" ]; then
    notebooks+=("$target")
  else
    echo "::error::$target is neither a notebook nor a directory"
    exit 1
  fi
done

if [ "${#notebooks[@]}" -eq 0 ]; then
  echo "::error::no notebooks found under: $*"
  exit 1
fi

failed=()
for nb in "${notebooks[@]}"; do
  out="$out_dir/${nb//\//__}"
  echo "::group::$nb"
  start=$SECONDS
  # --cwd: a notebook reads relative paths from its own directory, as it does when opened in Jupyter.
  # -k / --language: run every notebook on the current interpreter, whatever kernel metadata it was saved with.
  if papermill "$nb" "$out" -f "$params" -k python3 --language python --cwd "$(dirname "$nb")" --log-output; then
    status=ok
  else
    status=FAILED
    failed+=("$nb")
  fi
  echo "::endgroup::"
  printf '%-6s %4ds  %s\n' "$status" "$((SECONDS - start))" "$nb"
done

echo "Executed notebooks are in $out_dir"
if [ "${#failed[@]}" -gt 0 ]; then
  for nb in "${failed[@]}"; do
    echo "::error file=$nb::notebook raised; see its log group above"
  done
  exit 1
fi
echo "${#notebooks[@]} notebook(s) ran."
