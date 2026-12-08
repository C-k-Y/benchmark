#!/usr/bin/env bash
# PR 736, benchmark commit a6a45939ace26604076fc19a94b227db0452ab28.
# In that checkout, with AISBench dependencies installed:
#   bash pr736_cli_reproduce.sh templates   # print the three original Python templates
#   export AISBENCH_BASE_URL='http://<HOST>:<PORT>' AISBENCH_MODEL='<SERVED_MODEL>'
#   export AISBENCH_TOKENIZER='/path/to/matching/local/tokenizer'
#   PYTHON=python bash pr736_cli_reproduce.sh streaming
#   PYTHON=python bash pr736_cli_reproduce.sh nonstreaming
#
# The verification used the packaged presets and CLI overrides, with no custom INI or
# Python configuration file. "templates" shows exactly the Python sources used as input.
# The generated config snapshot is under <work-dir>/<timestamp>/configs/*.py.
# Shared effective model fields: type=VLLMResponsesAPI, batch_size=1, max_out_len=64,
# retry=1, request_rate=0, generation_kwargs={}. stream=True / False follows the preset.
# Effective dataset: SyntheticDataset, Type="string", RequestCount=3, test_range="[:3]".
# Uniform input MinValue=MaxValue=8, uniform output MinValue=MaxValue=64. No warmups.
# The output cap is a maximum: the service may finish early.
set -euo pipefail
umask 077
cd "$(git rev-parse --show-toplevel)"
config_root=ais_bench/benchmark/configs
case "${1:-}" in
  templates)
    for src in models/vllm_api/vllm_api_responses.py models/vllm_api/vllm_api_responses_stream.py datasets/synthetic/synthetic_gen_string.py; do
      printf '\n# %s/%s\n' "$config_root" "$src"
      cat "$config_root/$src"
    done
    exit 0 ;;
  streaming) preset=vllm_api_responses_stream ;;
  nonstreaming) preset=vllm_api_responses ;;
  *) echo "Usage: bash $0 {templates|streaming|nonstreaming}" >&2; exit 2 ;;
esac
: "${AISBENCH_BASE_URL:?Set the service root URL}"
: "${AISBENCH_MODEL:?Set the deployed model name}"
: "${AISBENCH_TOKENIZER:?Set a matching local tokenizer directory}"
root="${AISBENCH_BASE_URL%/}"
root="${root%/v1/responses}"
root="${root%/v1}"
work="$(mktemp -d "${TMPDIR:-/tmp}/pr736-cli-perf.XXXXXX")"
printf 'Mode %s; outputs: %s\n' "$preset" "$work"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" PYTHONDONTWRITEBYTECODE=1
# This is the 'ais_bench' console entry point, with the active checkout first on PYTHONPATH.
"${PYTHON:-python}" -B -c 'from ais_bench.benchmark.cli.main import main; main()' \
  --models "$preset" --datasets synthetic_gen_string --mode perf \
  --url "$root" --model-name "$AISBENCH_MODEL" --path "$AISBENCH_TOKENIZER" --batch-size 1 \
  --num-prompts 3 --request-count 3 --retry 1 --num-warmups 0 --max-out-len 64 \
  --string-config-input '{"Method":"uniform","Params":{"MinValue":8,"MaxValue":8}}' \
  --string-config-output '{"Method":"uniform","Params":{"MinValue":64,"MaxValue":64}}' \
  --generation-kwargs '{}' --work-dir "$work"

