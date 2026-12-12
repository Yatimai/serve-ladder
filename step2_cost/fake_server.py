"""serve-ladder step2_cost: a fake vLLM server for the client probe (client_probe.py), on processors only. It answers
POST /v1/completions the way vLLM streams a completion to vllm bench serve (vLLM 0.34.0,
vllm/benchmarks/lib/endpoint_request_func.py, async_request_openai_completions): server-sent events, one chunk per
output token ("data: {json}"), a last chunk with the usage and no choices, then "data: [DONE]". The first token comes
after ttft_ms, the next ones every itl_ms, max_tokens tokens in all (the client asks the trace's output length and
ignores the end of sequence). Without --record the prompt is not used, and the usage gives only completion_tokens, so
the client keeps its own count of the prompt's tokens, as with vLLM's usage it would get the same number.
Several worker processes share the port (SO_REUSEPORT), so that the fake server is never the slow side.
With --record <prefix>, each worker process also notes every prompt it receives, one JSON
line per request in <prefix>.<pid>.jsonl (a file per process, so that two writes never mix): the md5 of the prompt
written as json.dumps(prompt, separators=(",", ":")) (a list of token ids, as the hybrid trace's plugin hashes it), its
size, max_tokens and ignore_eos; never the prompt itself.
Usage: python3 fake_server.py --port 8000 --ttft-ms 400 --itl-ms 35 --workers 8 [--record <prefix>]
"""
import argparse
import asyncio
import hashlib
import json
import multiprocessing
import os
import time

from aiohttp import web


def record_line(body):
    """The note of one request: the md5 of its prompt, its size, max_tokens and ignore_eos (never the prompt)."""
    prompt = body.get("prompt")
    return json.dumps({"md5": hashlib.md5(json.dumps(prompt, separators=(",", ":")).encode()).hexdigest(),
                       "size": len(prompt) if isinstance(prompt, (list, str)) else None,
                       "max_tokens": body.get("max_tokens"), "ignore_eos": body.get("ignore_eos")}) + "\n"


def make_app(ttft_s, itl_s, record=None):
    notes = open("%s.%d.jsonl" % (record, os.getpid()), "a", buffering=1) if record else None

    async def completions(request):
        body = await request.json()
        if notes is not None:
            notes.write(record_line(body))
        n = int(body.get("max_tokens") or 1)
        resp = web.StreamResponse(headers={"Content-Type": "text/event-stream", "Cache-Control": "no-cache"})
        await resp.prepare(request)
        rid = "cmpl-fake-%d-%d" % (os.getpid(), time.monotonic_ns())
        await asyncio.sleep(ttft_s)
        for i in range(n):
            if i:
                await asyncio.sleep(itl_s)
            chunk = {"id": rid, "object": "text_completion", "model": body.get("model"),
                     "choices": [{"index": 0, "text": " x", "logprobs": None,
                                  "finish_reason": "length" if i == n - 1 else None}]}
            await resp.write(b"data: " + json.dumps(chunk).encode() + b"\n\n")
        usage = {"id": rid, "object": "text_completion", "model": body.get("model"), "choices": [],
                 "usage": {"completion_tokens": n}}
        await resp.write(b"data: " + json.dumps(usage).encode() + b"\n\n")
        await resp.write(b"data: [DONE]\n\n")
        await resp.write_eof()
        return resp

    async def health(request):
        return web.Response(text=str(os.getpid()))  # the probe counts the worker processes that answer

    async def models(request):
        return web.json_response({"object": "list", "data": [{"id": "super", "object": "model"}]})

    app = web.Application(client_max_size=64 * 1024 * 1024)
    app.add_routes([web.post("/v1/completions", completions), web.get("/health", health),
                    web.get("/v1/models", models)])
    return app


def serve(port, ttft_s, itl_s, record=None):
    web.run_app(make_app(ttft_s, itl_s, record), host="127.0.0.1", port=port, reuse_port=True, access_log=None,
                print=None, backlog=4096, keepalive_timeout=300)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--ttft-ms", type=float, required=True)
    ap.add_argument("--itl-ms", type=float, required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--record", default=None)
    a = ap.parse_args()
    procs = [multiprocessing.Process(target=serve, args=(a.port, a.ttft_ms / 1000, a.itl_ms / 1000, a.record))
             for _ in range(a.workers)]
    for p in procs:
        p.start()
    for p in procs:
        p.join()


if __name__ == "__main__":
    main()
