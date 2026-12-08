"""PR #736 verification. Run in the checkout with its existing Python environment."""
import argparse
import asyncio
import hashlib
import json
import os
import platform
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path.cwd().resolve()
sys.path.insert(0, str(ROOT))


def revision():
    return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()


def verify_usage(root):
    from ais_bench.benchmark.models import VLLMResponsesAPI
    from ais_bench.benchmark.models.output import RequestOutput
    from ais_bench.benchmark.openicl.icl_inferencer.output_handler.db_utils import init_db
    from ais_bench.benchmark.summarizers.default_perf import DefaultPerfSummarizer
    from ais_bench.benchmark.summarizers.perf_batch import _load_detail_rows
    from ais_bench.benchmark.utils.file.load_tokenizer import AISTokenizer
    from mmengine.config import ConfigDict
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    vocab_dir = root / "vocab"
    backend = Tokenizer(models.WordLevel({"[UNK]": 0, "hi": 1, "one": 2, "two": 3}, unk_token="[UNK]"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]").save_pretrained(vocab_dir)
    model = VLLMResponsesAPI(model="fixture", stream=True)
    cases = [
        ("full", {"input_tokens": 7, "output_tokens": 11}, (7, 11)),
        ("input only", {"input_tokens": 7}, (7, 2)),
        ("output only", {"output_tokens": 11}, (1, 11)),
        ("absent", None, (1, 2)),
        ("explicit zeros", {"input_tokens": 0, "output_tokens": 0}, (0, 0)),
    ]
    abbr = "response-fixture"
    perf_dir = root / "performances" / abbr
    db_dir = perf_dir / "db_data"
    db_dir.mkdir(parents=True)
    init_db(str(db_dir / "db")).close()
    rows = []
    for case, usage, expected in cases:
        out = RequestOutput(perf_mode=True)
        asyncio.run(model.get_request_body("hi", 16, out))
        assert asyncio.run(model.parse_stream_response({"type": "response.output_text.delta", "delta": "one two"}, out))
        event = {"response": {}, "type": "response.completed"}
        if usage is not None:
            event["response"]["usage"] = usage
        asyncio.run(model.parse_stream_response(event, out))
        out.success = True
        out.time_points = [1., 1.2]
        out.extra_perf_data["stream_end_time"] = 1.7
        record = out.get_metrics()
        rows.append(dict(record, db_name="db", time_points=record["time_points"].tolist()))
    (perf_dir / "demo_details.jsonl").write_text("\n".join(map(json.dumps, rows)) + "\n")
    cfg = {"attr": "service", "abbr": abbr, "stream": True, "path": str(vocab_dir)}
    ds = {"abbr": "demo", "type": "fixture", "infer_cfg": {"inferencer": "fixture"}}
    summary = DefaultPerfSummarizer(ConfigDict(models=[cfg], datasets=[ds], work_dir=str(root)), ConfigDict())
    results = summary._load_details_perf_data(cfg, [ds])
    tokenizer = AISTokenizer(str(vocab_dir))
    details = _load_detail_rows(perf_dir, "demo", True, count_tokens=lambda value: len(tokenizer.encode(value)))
    assert len(details) == len(results["ttft"]) == len(cases)
    for i, (case, usage, expected) in enumerate(cases):
        default = results["input_tokens"][i], results["output_tokens"][i]
        batch = details[i]["input_len"], details[i]["output_len"]
        assert default == batch == expected, (case, default, batch, expected)
        assert abs(results["latency"][i] - .7) < 1e-8 and abs(results["ttft"][i] - .2) < 1e-8
        assert abs(details[i]["latency"] - 700) < 1e-7 and abs(details[i]["ttft"] - 200) < 1e-7
        assert results["tpot"][i] is None and len(results["itl"][i]) == 0
        assert details[i]["tpot"] is None and details[i]["itl"] is None
        print(f"{case:<16}  default={default!s:<9} batch={batch!s:<9} TTFT=200ms E2E=700ms")
    print("PASS: full/partial/absent usage and explicit zeros, actual local tokenizer, both detail readers")


def fixture(root, records):
    path = root / "bench_details.jsonl"
    with path.open("w") as fh:
        for i in range(records):
            start = float(i)
            fh.write(json.dumps(dict(id=i, success=True, db_name="inline", input_tokens=16, output_tokens=3,
                                     input="prompt", prediction="abc", time_points=[start, start+.1, start+.2, start+.3])) + "\n")


def worker(fixture_path, repeats):
    from ais_bench.benchmark.summarizers import perf_batch
    assert Path(perf_batch.__file__).resolve().is_relative_to(ROOT), perf_batch.__file__
    def run():
        rows = perf_batch._load_detail_rows(fixture_path, "bench", True)
        assert rows and rows[-1]["output_len"] == 3 and rows[-1]["ttft"] > 0
        return len(rows)
    count = run()
    values = []
    for _ in range(repeats):
        start = time.perf_counter()
        run()
        values.append((time.perf_counter() - start) * 1000)
    print("SAMPLE " + json.dumps({"count":count, "times_ms":values}))


def compare(root, base, records, repeats):
    fixture(root, records)
    baseline = root / "baseline"
    baseline.mkdir()
    resolve = subprocess.run(["git","rev-parse","--verify",base+"^{commit}"],capture_output=True,text=True)
    if resolve.returncode == 0:
        base_sha = resolve.stdout.strip()
        with subprocess.Popen(["git", "archive", base_sha, "ais_bench"], stdout=subprocess.PIPE) as archive:
            subprocess.run(["tar", "-xf", "-", "-C", str(baseline)], stdin=archive.stdout, check=True)
            if archive.wait():
                raise RuntimeError("git archive failed")
    else:
        packed = Path(__file__).with_name("pr736-base-c90a1f7.tar.gz")
        if base != "c90a1f787f0a29e211a08815c56a24d4603bd5d2" or not packed.is_file():
            raise RuntimeError(f"Missing baseline commit {base}. Bring its Git object or the verified companion archive.")
        if hashlib.sha256(packed.read_bytes()).hexdigest() != "777d48dab2929d7bc7ab2edb866cdf53ec3fd4300aacd766cbbaf2af6ba44a9c":
            raise RuntimeError("Baseline source archive checksum mismatch")
        base_sha = base
        subprocess.run(["tar", "-xzf", str(packed), "-C", str(baseline)], check=True)
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    series = {"base": [], "head": []}
    script = str(Path(__file__).resolve())
    # Counterbalance startup order; exclude imports and warm-up from each timer.
    for label, checkout in [("base",baseline),("head",ROOT),("head",ROOT),("base",baseline)]:
        run = subprocess.run([sys.executable, "-B", script, "_worker", str(root), str(repeats)],
                             cwd=checkout, env=env, text=True, stdout=subprocess.PIPE, check=True)
        sample = json.loads(next(line[7:] for line in run.stdout.splitlines() if line.startswith("SAMPLE ")))
        assert sample["count"] == records
        series[label].extend(sample["times_ms"])
    for label, commit in [("base", base_sha),("head", revision())]:
        data = series[label]
        print(f"{label} {commit[:12]} median={statistics.median(data):.2f}ms "
              f"range=[{min(data):.2f},{max(data):.2f}]ms n={len(data)}")
    ratio = statistics.median(series["head"])/statistics.median(series["base"])
    print(f"head/base median elapsed ratio: {ratio:.3f}x, {records} legacy chat detail rows per run.")
    print("Scope: JSONL reading + per-request timing derivation, known usage, cached local files. "
          "Excludes model serving, HTML plotting and network.")


def main():
    if len(sys.argv) == 4 and sys.argv[1] == "_worker":
        worker(Path(sys.argv[2]), int(sys.argv[3]))
        return
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["usage", "cost"])
    p.add_argument("--base", default="c90a1f787f0a29e211a08815c56a24d4603bd5d2")
    p.add_argument("--records", type=int, default=5000)
    p.add_argument("--repeats", type=int, default=5)
    a = p.parse_args()
    if not (1 <= a.records <= 100000 and 1 <= a.repeats <= 50):
        p.error("records and repeats must be positive and within the documented range")
    print(f"checkout={revision()} python={platform.python_version()} arch={platform.machine()}", flush=True)
    with tempfile.TemporaryDirectory(prefix="aisbench-pr736-") as tmp:
        if a.mode == "usage":
            verify_usage(Path(tmp))
        else:
            compare(Path(tmp), a.base, a.records, a.repeats)


if __name__ == "__main__":
    main()

