"""Run in the AISBench checkout: python -B /tmp/pr736_http_check.py"""
import asyncio
import json
import math
import sys
import tempfile
import time
from pathlib import Path

from aiohttp import ClientSession, ClientTimeout, web

sys.path.insert(0, str(Path.cwd()))
from ais_bench.benchmark.models import VLLMResponsesAPI
from ais_bench.benchmark.models.output import RequestOutput
from ais_bench.benchmark.summarizers.perf_batch import _load_detail_rows


CASES = {
    "completed": (["hello", " world"], 2),
    "textless": ([], 0),
    "multi-token chunk": (["one two three four"], 4),
}


async def main():
    sent = {}

    async def handle(request):
        body = await request.json()
        case = body["input"][0]["content"]
        assert body["input"] == [{"role": "user", "content": case}]
        assert body["stream"] is True and body["model"] == "local-fixture"
        assert body["max_output_tokens"] == 16
        chunks, tokens = CASES[case]
        resp = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await resp.prepare(request)

        async def emit(kind, **fields):
            payload = json.dumps(dict(type=kind, **fields))
            await resp.write(f"event: {kind}\ndata: {payload}\n\n".encode())

        await emit("response.created", response={"status": "in_progress"})
        await emit("response.output_text.delta", delta="")
        for chunk in chunks:
            await asyncio.sleep(0.10)
            if case not in sent:
                sent[case] = {"first_text": time.perf_counter()}
            await emit("response.output_text.delta", delta=chunk)
        await asyncio.sleep(0.50)
        sent.setdefault(case, {})["end"] = time.perf_counter()
        await emit("response.completed", response={
            "status": "completed", "usage": {"input_tokens": 5, "output_tokens": tokens}
        })
        await resp.write_eof()
        return resp

    app = web.Application()
    app.router.add_post("/v1/responses", handle)
    runner = web.AppRunner(app)
    await runner.setup()
    try:
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = runner.addresses[0][1]
        model = VLLMResponsesAPI(model="local-fixture", stream=True, retry=1,
                                 host_ip="127.0.0.1", host_port=port)
        print("PR #736 | Live loopback HTTP fixture | No model inference")
        print(f"POST {model.url}  ->  AISBench batch report")
        print("Case                Chunks  Usage(in/out)  TTFT(ms)   E2E(ms)   TPOT/ITL")
        async with ClientSession(trust_env=False, timeout=ClientTimeout(total=15)) as session:
            for case, (chunks, tokens) in CASES.items():
                out = await model.generate(case, 16, RequestOutput(perf_mode=True), session=session)
                record = out.get_metrics()
                assert record["success"], record.get("error_info")
                assert record["prediction"] == "".join(chunks)
                assert (record["input_tokens"], record["output_tokens"]) == (5, tokens)
                points = record["time_points"].tolist()
                assert len(points) == 1 + len(chunks)
                end = record["extra_perf_data"]["stream_end_time"]
                assert end >= sent[case]["end"] > points[-1]
                if chunks:
                    assert points[1] >= sent[case]["first_text"] > points[0]

                record.update(db_name="local", time_points=points)
                with tempfile.TemporaryDirectory() as folder:
                    path = Path(folder)
                    (path / "local_details.jsonl").write_text(json.dumps(record), encoding="utf-8")
                    row, = _load_detail_rows(path, "local", ttft_valid=True)
                assert row["success"] and (row["input_len"], row["output_len"]) == (5, tokens)
                assert math.isclose(row["latency"], (end - points[0]) * 1000)
                if chunks:
                    assert math.isclose(row["ttft"], (points[1] - points[0]) * 1000)
                else:
                    assert row["ttft"] is None
                assert row["tpot"] is None and row["itl"] is None
                ttft = "n/a" if row["ttft"] is None else f"{row['ttft']:.1f}"
                print(f"{case:<19} {len(chunks):>4}       5/{tokens:<6} {ttft:>8}  "
                      f"{row['latency']:>8.1f}     n/a")
        print("PASS  3/3 | Measured E2E ends at response.completed.")
        print("Text deltas carry no per-token timestamps; TPOT and ITL are unavailable.")
    finally:
        await runner.cleanup()


if __name__ == "__main__":
    asyncio.run(main())
