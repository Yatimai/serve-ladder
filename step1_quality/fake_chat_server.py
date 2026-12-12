"""serve-ladder, step 1: a fake vLLM server for stage 0, on processors only, without any model, so
that the whole path of NVIDIA's tool (offline preparation, relay, requests, graders, scores), the client of probe S
and the resume tests run before a GPU is rented (as step2_cost/fake_server.py did for the bench).

It answers POST /v1/chat/completions the way vLLM 0.34.0 answers a request that is not streamed (NeMo Skills sends
stream false): one JSON chat completion whose message has the final answer in "content" and the thinking in
"reasoning" (vLLM 0.34.0's name), a finish reason, and the usage. The answer is fixed by the request:
  - a ten-choice question (MMLU-Pro's prompt asks for 'Answer: \\boxed{A/B/.../J}'): "Answer: \\boxed{X}";
  - a four-choice question (GPQA's prompt asks for 'Answer: A/B/C/D'): "Answer: X";
  - anything else (IFBench, probe S): a fixed sentence;
X is drawn from the md5 of the last message and the seed, so the grades vary from one question and one seed to the
next; one request in 13 (same hash) is cut like a thinking that never closed (finish "length", content null), which
the tool counts wrong. The number of tokens of an answer comes from the same hash (50 to 2,000, at most the request's
max tokens); the answer arrives after delay_s plus that number times itl_ms.
GET /metrics gives the counters the program reads, with vLLM's names: vllm:num_requests_running (requests being
answered), vllm:num_requests_waiting (0), vllm:generation_tokens_total and vllm:prompt_tokens_total (of the finished
answers), vllm:request_success_total by finish reason, without the requests their client closed (vLLM 0.34.0 does
not count them there: async_llm.py abort, output_processor.py abort_requests; the count of the requests sent again
reads this counter). GET /health and /v1/models answer as vLLM; any other request
gets 404 or 405 (NeMo Skills' wait loop sends curl -X PUT to the relay, which forwards it).
Every request is written to the request log (JSON lines): its time, method and path, and for a chat request its
sampling fields, the md5 of its last message, and whether it finished or was cancelled (the client closed it). No
message text is written anywhere.
Usage: python3 fake_chat_server.py --port 8001 --log <requests.jsonl> [--delay-s 0.05] [--itl-ms 0]
"""
import argparse
import asyncio
import hashlib
import json
import threading
import time

from aiohttp import web

TEN = "A/B/C/D/E/F/G/H/I/J"
FOUR = "'Answer: A/B/C/D'"
SENTENCE = "This is a fixed answer from the fake server."


def _last_text(messages):
    for m in reversed(messages or []):
        c = m.get("content")
        if isinstance(c, str):
            return c
        if isinstance(c, list):
            return " ".join(p.get("text", "") for p in c if isinstance(p, dict))
    return ""


def kind_of(text):
    """ten (a ten-choice question: MMLU-Pro), four (four choices: GPQA) or other (IFBench, probe S)."""
    return "ten" if TEN in text else "four" if FOUR in text else "other"


def plan_answer(body):
    """The fixed answer to a chat request: (content or None, reasoning, finish reason, completion tokens, md5 of the
    last message, kind of question)."""
    text = _last_text(body.get("messages"))
    md5 = hashlib.md5(text.encode("utf-8")).hexdigest()
    kind = kind_of(text)
    h = int(hashlib.md5(("%s|%s" % (text, body.get("seed"))).encode("utf-8")).hexdigest(), 16)
    limit = int(body.get("max_completion_tokens") or body.get("max_tokens") or 2000)
    tokens = min(limit, 50 + h % 1951)
    if h % 13 == 0:
        return None, "unfinished fake thinking", "length", limit, md5, kind
    content = {"ten": "Answer: \\boxed{%s}" % "ABCDEFGHIJ"[h % 10], "four": "Answer: %s" % "ABCD"[h % 4],
               "other": SENTENCE}[kind]
    return content, "fake thinking", "stop", tokens, md5, kind


class State:
    def __init__(self, log_path, served, delay_s, itl_ms):
        self.log_path, self.served, self.delay_s, self.itl_s = log_path, served, delay_s, itl_ms / 1000.0
        self.lock = threading.Lock()
        self.running = 0
        self.gen_tokens = 0
        self.prompt_tokens = 0
        self.success = {"stop": 0, "length": 0}
        self.cancelled = 0  # closed by their client: not in vllm:request_success_total, as in vLLM 0.34.0
        self.log = open(log_path, "a", buffering=1)

    def write(self, entry):
        with self.lock:
            self.log.write(json.dumps(entry, sort_keys=True) + "\n")


def make_app(st):
    async def chat(request):
        t0 = time.time()
        body = await request.json()
        content, reasoning, finish, tokens, md5, kind = plan_answer(body)
        prompt_tokens = max(1, len(_last_text(body.get("messages")).split()))
        entry = {"t": round(t0, 3), "method": "POST", "path": request.path, "kind": kind, "seed": body.get("seed"),
                 "max_completion_tokens": body.get("max_completion_tokens"), "max_tokens": body.get("max_tokens"),
                 "temperature": body.get("temperature"), "top_p": body.get("top_p"),
                 "chat_template_kwargs": body.get("chat_template_kwargs"),
                 "skip_special_tokens": body.get("skip_special_tokens"), "stream": body.get("stream"),
                 "model": body.get("model"), "messages": len(body.get("messages") or []),
                 "roles": [m.get("role") for m in body.get("messages") or []], "last_message_md5": md5,
                 "keys": sorted(body)}
        st.running += 1
        try:  # the time of an answer of at most 2,000 tokens, even for a cut one (it claims the request's limit)
            await asyncio.sleep(st.delay_s + min(tokens, 2000) * st.itl_s)
        except asyncio.CancelledError:
            st.running -= 1
            st.cancelled += 1
            entry.update(outcome="cancelled", t_end=round(time.time(), 3))
            st.write(entry)
            raise
        st.running -= 1
        st.gen_tokens += tokens
        st.prompt_tokens += prompt_tokens
        st.success[finish] += 1
        entry.update(outcome=finish, completion_tokens=tokens, t_end=round(time.time(), 3))
        st.write(entry)
        return web.json_response({
            "id": "chatcmpl-fake-%d" % time.monotonic_ns(), "object": "chat.completion", "created": int(t0),
            "model": body.get("model") or st.served,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": content, "reasoning": reasoning,
                                                 "tool_calls": []},
                         "logprobs": None, "finish_reason": finish, "stop_reason": None}],
            "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": tokens,
                      "total_tokens": prompt_tokens + tokens}})

    async def metrics(request):
        labels = 'engine="0",model_name="%s"' % st.served
        lines = ["# TYPE vllm:num_requests_running gauge",
                 "vllm:num_requests_running{%s} %.1f" % (labels, st.running),
                 "# TYPE vllm:num_requests_waiting gauge",
                 "vllm:num_requests_waiting{%s} 0.0" % labels,
                 "# TYPE vllm:generation_tokens_total counter",
                 "vllm:generation_tokens_total{%s} %.1f" % (labels, st.gen_tokens),
                 "# TYPE vllm:prompt_tokens_total counter",
                 "vllm:prompt_tokens_total{%s} %.1f" % (labels, st.prompt_tokens),
                 "# TYPE vllm:request_success_total counter"]
        lines += ['vllm:request_success_total{%s,finished_reason="%s"} %.1f' % (labels, r, n)
                  for r, n in sorted(st.success.items())]
        return web.Response(text="\n".join(lines) + "\n", content_type="text/plain")

    async def health(request):
        return web.Response(text="")

    async def models(request):
        return web.json_response({"object": "list", "data": [{"id": st.served, "object": "model"}]})

    @web.middleware
    async def log_others(request, handler):
        if not (request.method == "POST" and request.path == "/v1/chat/completions"):
            st.write({"t": round(time.time(), 3), "method": request.method, "path": request.path, "outcome": "other"})
        return await handler(request)

    app = web.Application(client_max_size=64 * 1024 * 1024, middlewares=[log_others])
    app.add_routes([web.post("/v1/chat/completions", chat), web.get("/metrics", metrics), web.get("/health", health),
                    web.get("/v1/models", models)])
    return app


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8001)
    ap.add_argument("--log", required=True)
    ap.add_argument("--served-model-name", default="super")
    ap.add_argument("--delay-s", type=float, default=0.05)
    ap.add_argument("--itl-ms", type=float, default=0.0)
    a = ap.parse_args()
    st = State(a.log, a.served_model_name, a.delay_s, a.itl_ms)
    print("fake chat server on 127.0.0.1:%d, delay %.3f s, %.3f ms per token" % (a.port, a.delay_s, a.itl_ms),
          flush=True)
    # handler_cancellation: a request whose client is gone is stopped, as vLLM 0.34.0 aborts it (with_cancellation);
    # aiohttp's default (off) would leave it running
    web.run_app(make_app(st), host="127.0.0.1", port=a.port, print=None, access_log=None, keepalive_timeout=300,
                handler_cancellation=True)


if __name__ == "__main__":
    main()
