#!/usr/bin/env bash
set -euo pipefail
tools_dir="$(cd "$(dirname "$0")" && pwd)"
cd "$(git rev-parse --show-toplevel)"
python_bin="${PYTHON:-python}"
export PYTHONDONTWRITEBYTECODE=1
"$python_bin" -VV
git show -s --format="%h %s" HEAD
"$python_bin" -B "$tools_dir/pr736_http_check.py"
"$python_bin" -B "$tools_dir/pr736_report_perf.py" usage
"$python_bin" -B -m pytest -q -rs --disable-warnings -p no:cacheprovider \
  tests/UT/models/api_models tests/UT/models/test_output.py tests/UT/calculators \
  tests/UT/summarizers \
  tests/UT/utils/visualization/test_summarize_plot.py
"$python_bin" -B -m pytest -q -rs --disable-warnings -p no:cacheprovider \
  tests/UT/cli/test_argument_parser.py tests/UT/cli/test_config_manager.py \
  tests/UT/cli/test_workers.py tests/UT/cli/test_perf_manifest.py \
  tests/UT/utils/config/test_build.py tests/UT/utils/visualization/test_rps_distribution_plot.py \
  tests/UT/openicl/icl_inferencer/test_icl_base_api_inferencer.py \
  tests/UT/openicl/icl_inferencer/output_handler/test_base_handler.py \
  tests/UT/openicl/icl_inferencer/output_handler/test_gen_inferencer_output_handler.py
"$python_bin" -B "$tools_dir/pr736_report_perf.py" cost --base "${BASE_REF:-c90a1f787f0a29e211a08815c56a24d4603bd5d2}"

