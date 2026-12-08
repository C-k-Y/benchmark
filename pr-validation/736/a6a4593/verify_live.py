"""Verify the AISBench Responses adapter and the default/batch reports on a deployed endpoint."""

import argparse
import asyncio
import csv
import json
import math
import os
import re
import shutil
import sys
from contextlib import contextmanager
from getpass import getpass
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp
from urllib.parse import urlsplit, urlunsplit

PROMPT = "/no_think Write one complete sentence about a blue sky, using at least ten words."
MODES = ("nonstream", "stream")


class ProbeError(Exception):
    """Only fixed, safe-to-display diagnostic messages belong here."""


def require(ok, message):
    if not ok:
        raise ProbeError(message)


def api_root(raw):
    url = urlsplit(raw)
    require(
        url.scheme in ("http", "https")
        and url.hostname
        and not url.username
        and not url.password
        and not url.query
        and not url.fragment,
        "Expected an HTTP(S) base URL without credentials, query or fragment.",
    )
    path = url.path.rstrip("/")
    for suffix in ("/v1/responses", "/v1"):
        if path.endswith(suffix):
            path = path[: -len(suffix)]
            break
    return urlunsplit((url.scheme, url.netloc, path + "/", "", ""))


@contextmanager
def quiet():
    # AISBench and underlying libraries may log URLs or server errors. Suppress both
    # file descriptors, including output from the summarizer's child processes.
    with open(os.devnull, "w") as sink:
        sys.stdout.flush()
        sys.stderr.flush()
        saved = [os.dup(1), os.dup(2)]
        try:
            for fd in (1, 2):
                os.dup2(sink.fileno(), fd)
            yield
        finally:
            sys.stdout.flush()
            sys.stderr.flush()
            for fd, original in zip((1, 2), saved):
                os.dup2(original, fd)
                os.close(original)


def stage_plan(load):
    return [
        (f"{mode}-c{concurrency}", mode == "stream", concurrency, 3 if load else 1)
        for concurrency in ((1, 2) if load else (1,))
        for mode in MODES
    ]


async def measure(args, root, key, result):
    from aiohttp import ClientSession, ClientTimeout, TraceConfig
    from contextvars import ContextVar
    from ais_bench.benchmark.models import VLLMResponsesAPI, VLLMCustomAPIChat
    from ais_bench.benchmark.models.output import RequestOutput

    code = ContextVar("http_status", default=None)
    trace = TraceConfig()

    async def reject_redirect(*unused):
        raise ProbeError("Redirect refused. Provide the final service URL.")

    async def record_status(session, context, params):
        code.set(params.response.status)

    trace.on_request_redirect.append(reject_redirect)
    trace.on_request_end.append(record_status)
    records = {}
    async with ClientSession(timeout=ClientTimeout(total=args.timeout), trace_configs=[trace]) as session:
        for name, stream, concurrency, size in stage_plan(args.load_test):
            adapter = VLLMResponsesAPI(url=root, model=args.model, stream=stream, api_key=key, retry=1,
                                       generation_kwargs={"temperature": 0, "store": False})
            slots = asyncio.Semaphore(concurrency)

            async def one_request():
                async with slots:
                    output = await adapter.generate(
                        PROMPT, args.max_tokens, RequestOutput(perf_mode=True), session=session
                    )
                    return output.get_metrics(), code.get()

            replies = await asyncio.gather(*(one_request() for _ in range(size)))
            good = [raw for raw, status in replies if raw["success"]]
            result["stages"][name] = {
                "concurrency": concurrency,
                "requests": size,
                "success": len(good),
                "http_status": [status for _, status in replies],
            }
            records[name] = good
            if len(good) != size:
                raise ProbeError(f"{name}: service request failed; stopped the remaining stages.")
        if args.check_chat:
            legacy = VLLMCustomAPIChat(url=root, model=args.model, stream=False, api_key=key, retry=1)
            answer = await legacy.generate(PROMPT, args.max_tokens, RequestOutput(perf_mode=True), session=session)
            chat = {"success": answer.success, "http_status": code.get()}
            if answer.success:
                chat["text_chars"] = len(answer.content)
                chat["e2e_ms"] = (answer.time_points[-1] - answer.time_points[0]) * 1000
                chat["input_output_tokens"] = [answer.input_tokens, answer.output_tokens]
            elif code.get() in (404, 405, 501):
                chat["outcome"] = "unavailable_at_this_endpoint"
            else:
                chat["outcome"] = "request_failed"
            result["legacy_chat"] = chat
    return records


def report_rows(work, records, stages, tokenizer_path):
    from numpy import percentile
    from ais_bench.benchmark.models import VLLMResponsesAPI
    from ais_bench.benchmark.openicl.icl_inferencer.output_handler.db_utils import init_db, save_numpy_to_db
    from ais_bench.benchmark.utils.file.load_tokenizer import AISTokenizer

    configs, combos = [], []
    tokenizer = None
    for index, (name, rows) in enumerate(records.items()):
        stage = stages[name]
        concurrency = stage["concurrency"]
        stream = name.startswith("stream-")
        perf = work / "performances" / name
        (perf / "db_data").mkdir(parents=True)
        conn = init_db(str(perf / "db_data" / "timing.db"))
        started, ended, observed = [], [], []
        try:
            with (perf / "probe_details.jsonl").open("w") as file:
                for n, raw in enumerate(rows):
                    points = raw["time_points"].tolist()
                    require(points and points == sorted(points), f"{name}: missing or unordered timestamps.")
                    end = raw["extra_perf_data"].get("stream_end_time") if stream else points[-1]
                    require(end is not None and end >= points[-1], f"{name}: inconsistent terminal time.")
                    require(stream or len(points) == 2, f"{name}: invalid nonstream timing.")
                    started.append(points[0])
                    ended.append(end)
                    usage = [raw["input_tokens"], raw["output_tokens"]]
                    require(all(v is None or (type(v) is int and v >= 0) for v in usage), f"{name}: invalid usage.")
                    counts = usage.copy()
                    if None in counts:
                        require(
                            tokenizer_path,
                            f"{name}: add --tokenizer with the matching local tokenizer to verify missing counts.",
                        )
                        tokenizer = tokenizer or AISTokenizer(tokenizer_path, False)
                        for i, field in enumerate(("input", "prediction")):
                            if counts[i] is None:
                                counts[i] = len(tokenizer.encode(raw[field]))
                    observed.append(
                        {
                            "server_usage": usage,
                            "input_tokens": counts[0],
                            "output_tokens": counts[1],
                            "text_chars": len(raw["prediction"]),
                            "text_deltas": len(points) - 1 if stream else None,
                            "e2e_ms": (end - points[0]) * 1000,
                            "ttft_ms": (points[1] - points[0]) * 1000 if stream and len(points) > 1 else None,
                        }
                    )
                    ref = save_numpy_to_db(conn, raw["time_points"])
                    detail = dict(raw, id=n, uuid=f"request-{n}", db_name="timing.db", time_points={"__db_ref__": ref})
                    file.write(json.dumps(detail) + "\n")
                conn.commit()
        finally:
            conn.close()
        window = max(ended) - min(started)
        require(window > 0, f"{name}: no measurable request window.")
        durations = [row["e2e_ms"] for row in observed]
        ttfts = [row["ttft_ms"] for row in observed if row["ttft_ms"] is not None]
        stage.update(
            request_window_ms=window * 1000,
            requests_per_second=len(rows) / window,
            input_tokens=sum(row["input_tokens"] for row in observed),
            output_tokens=sum(row["output_tokens"] for row in observed),
            measurements=observed,
            e2e_mean_ms=sum(durations) / len(rows),
            e2e_p50_ms=float(percentile(durations, 50)),
            e2e_p99_ms=float(percentile(durations, 99)),
            ttft_p50_ms=float(percentile(ttfts, 50)) if ttfts else None,
            tpot_ms=None,
            itl_ms=None,
        )
        stage["output_tokens_per_second"] = stage["output_tokens"] / window
        configs.append(
            dict(
                type=VLLMResponsesAPI,
                abbr=name,
                summarizer_abbr=name,
                attr="service",
                stream=stream,
                batch_size=concurrency,
                path=tokenizer_path,
            )
        )
        combos.append(
            dict(
                index=index,
                model_abbr=name,
                dataset_abbr="probe",
                batch_size=concurrency,
                num_prompts=len(rows),
                request_count=len(rows),
                model_config={"abbr": name, "stream": stream, "ttft_valid": stream},
            )
        )
    return configs, combos


def verify_charts(html, stages):
    groups = []
    current = {}
    for match in re.finditer(r'Plotly\.newPlot\(\s*"[^"]+",\s*(?=\[)', html):
        traces, _ = json.JSONDecoder().raw_decode(html[match.end() :])
        series = {
            t.get("name"): list(zip(t["x"], t["y"]))
            for t in traces
            if t.get("x") and all(type(x) is int for x in t["x"]) and t.get("y")
        }
        if "Latency" in series:
            current = {"Latency": series["Latency"]}
        elif current:
            current.update(series)
            if "Status" in series:
                groups.append(current)
                current = {}
    require(len(groups) == len(stages), "Batch report lacks a request chart.")
    for (name, stage), group in zip(stages.items(), groups):
        for series, metric in (
            ("Latency", "e2e_ms"),
            ("TTFT", "ttft_ms"),
            ("Input Tokens", "input_tokens"),
            ("Output Tokens", "output_tokens"),
        ):
            expected = [(i, r[metric]) for i, r in enumerate(stage["measurements"], 1) if r[metric] is not None]
            actual = group.get(series, [])
            require(
                len(actual) == len(expected)
                and all(i == j and math.isclose(a, b, abs_tol=0.001) for (i, a), (j, b) in zip(actual, expected)),
                f"{name}: batch {series} disagrees with observed requests.",
            )
        require(not {"TPOT", "ITL"}.intersection(group), f"{name}: batch chart advertised per-token timing.")


def reports(work, dest, records, stages, tokenizer_path):
    from mmengine import ConfigDict
    from ais_bench.benchmark.calculators.default_perf_metric_calculator import DefaultPerfMetricCalculator
    from ais_bench.benchmark.summarizers.default_perf import DefaultPerfSummarizer

    configs, combos = report_rows(work, records, stages, tokenizer_path)
    (work / "combos_manifest.json").write_text(json.dumps({"schema_version": 1, "cli_args": {}, "combos": combos}))
    cfg = ConfigDict(
        work_dir=str(work),
        models=configs,
        datasets=[dict(abbr="probe", type="ProbeDataset", infer_cfg={"inferencer": "generate"})],
    )
    DefaultPerfSummarizer(cfg, ConfigDict(type=DefaultPerfMetricCalculator)).summarize()
    summary = work / "batch_perf_summary.csv"
    with summary.open() as file:
        content = list(csv.reader(file))
    separator = content.index([])
    combined = {
        r["Model Abbr"]: r for r in (dict(zip(content[separator + 1], cells)) for cells in content[separator + 2 :])
    }
    for name, stage in stages.items():
        perf = work / "performances" / name
        common = {k: v["total"] for k, v in json.loads((perf / "probe.json").read_text()).items()}
        for field, key in (
            ("Total Input Tokens", "input_tokens"),
            ("Total Generated Tokens", "output_tokens"),
            ("Success Requests", "success"),
            ("Benchmark Duration", "request_window_ms"),
            ("Request Throughput", "requests_per_second"),
            ("Output Token Throughput", "output_tokens_per_second"),
        ):
            for source in (common, combined[name]):
                value = float(str(source[field]).split()[0])
                require(math.isclose(value, stage[key], abs_tol=0.000051), f"{name}: report {field} differs.")
        with (perf / "probe.csv").open() as file:
            metrics = {row["Performance Parameters"]: row for row in csv.DictReader(file)}
        for metric, stat, key in (
            ("E2EL", "Average", "e2e_mean_ms"),
            ("E2EL", "Median", "e2e_p50_ms"),
            ("E2EL", "P99", "e2e_p99_ms"),
            ("TTFT", "Median", "ttft_p50_ms"),
        ):
            expected = stage[key]
            if expected is None:
                require(metric not in metrics, f"{name}: default report fabricated {metric}.")
            else:
                value = float(metrics[metric][stat].split()[0])
                require(math.isclose(value, expected, abs_tol=0.051), f"{name}: report {metric} {stat} differs.")
        require("TPOT" not in metrics and "ITL" not in metrics, f"{name}: default report advertised per-token timing.")
        for suffix in ("csv", "json"):
            shutil.copyfile(perf / f"probe.{suffix}", dest / f"{name}.{suffix}")
    verify_charts((work / "batch_perf_report.html").read_text(), stages)
    shutil.copyfile(work / "batch_perf_report.html", dest / "batch.html")
    shutil.copyfile(summary, dest / "batch.csv")


def main():
    parser = argparse.ArgumentParser(description="Verify real Responses API requests and AISBench report exports.")
    parser.add_argument("--run", action="store_true", help="enable the selected requests")
    parser.add_argument("--base-url", default=os.getenv("AISBENCH_BASE_URL"), help="service root, /v1 or /v1/responses")
    parser.add_argument("--model", default=os.getenv("AISBENCH_MODEL"), help="deployed model ID")
    parser.add_argument(
        "--load-test", action="store_true", help="3 requests per mode at concurrency 1 and 2 (12 total)"
    )
    parser.add_argument(
        "--check-chat", action="store_true", help="also send 1 nonstream request via the legacy Chat adapter"
    )
    parser.add_argument("--ask-key", action="store_true", help="read bearer key without echo (else AISBENCH_API_KEY)")
    parser.add_argument("--tokenizer", help="matching local Hugging Face tokenizer, used only when usage is absent")
    parser.add_argument("--timeout", type=float, default=90, help="timeout in seconds for each request")
    parser.add_argument("--max-tokens", type=int, default=32)
    parser.add_argument("--output-parent", help="existing directory for sanitized results; defaults to system temp")
    args = parser.parse_args()
    if not args.run:
        print("Offline. Pass --run with --base-url and --model to contact the provided service.")
        return 0
    if not args.base_url or not args.model or args.timeout <= 0 or args.max_tokens <= 0:
        parser.error("Set a base URL, model, positive timeout and positive max-tokens.")
    os.umask(0o077)
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
    result = {"stages": {}, "load_test": args.load_test, "output_token_limit": args.max_tokens}
    destination = Path(mkdtemp(prefix="pr736-validation-", dir=args.output_parent)).resolve()
    try:
        root = api_root(args.base_url)
        key = getpass("Bearer key: ") if args.ask_key else os.getenv("AISBENCH_API_KEY", "")
        with quiet(), TemporaryDirectory(prefix="pr736-report-work-") as private_work:
            records = asyncio.run(measure(args, root, key, result))
            reports(Path(private_work), destination, records, result["stages"], args.tokenizer)
        result["validation"] = (
            "incomplete" if result.get("legacy_chat", {}).get("outcome") == "request_failed" else "passed"
        )
    except Exception as exc:
        result["validation"] = "incomplete"
        result["reason"] = str(exc) if isinstance(exc, ProbeError) else f"{type(exc).__name__} during verification"
    (destination / "verified.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    print("Local evidence:", destination)
    return int(result["validation"] != "passed")


if __name__ == "__main__":
    sys.exit(main())
