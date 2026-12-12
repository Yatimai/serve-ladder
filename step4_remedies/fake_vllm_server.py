"""serve-ladder, step 4: a fake vLLM server for nixl_probe.py's dry run, on CPU, without any model.

It takes vLLM's own command line (`<model> --port P [--kv-transfer-config JSON] [--served-model-name N] ...`, every
other option ignored) and plays the part the probe gives that server, on 127.0.0.1:
  kv_producer (P, the prefill server): one token, and kv_transfer_params for the decode server, as vLLM's NIXL connector
      on the prefill side;
  kv_consumer (D, the decode server): when the request carries P's kv_transfer_params, one NIXL transfer is counted
      (the prompt then comes from P but for its last token, recomputed here, as vLLM does for Mamba models), then the
      answer;
  no connector (the normal server): the answer.
The answer to a gsm8k question is its reference solution, read offline from gsm8k's test split (HF_HOME, the same files
lm-eval reads), so the accuracy is 1.0 unless the case says otherwise; any other prompt gets a fixed text.
GET /metrics exposes, through prometheus_client as vLLM does, the counters the probe's rule reads, with vLLM 0.34.0's
names, types and labels (model_name, engine; source; finished_reason), all created at start-up: the NIXL ones only with
a connector (kv_connector/v1/metrics.py, nixl/stats.py), the others always (v1/metrics/loggers.py).
As measured at Modal, NIXL fails under gVisor unless UCX's error handling is off: a P or D server whose
kv-transfer-config lacks kv_connector_extra_config.ucx_backend_params.ucx_error_handling_mode = "none" stops at
start-up, as a server whose NIXL cannot open, so the dry run fails unless both configurations carry that setting.

Cases (--case), one per way the rule must pass or fail:
  ok             all is well: the rule passes;
  no_transfer    D ignores P's kv_transfer_params and computes every prompt itself: no transfer;
  failed         D counts one failed NIXL transfer (and still answers);
  absent         D has no failure counter (vllm:nixl_num_failed_transfers missing);
  floor          every answer is wrong, on every server: both phases at 0, under the floor;
  trial_fail     D answers every request with an HTTP 500 (a KV load failure, counted as finished "error");
  retry          D answers one gsm8k request with an HTTP 500, not counted, then its retry: only lm-eval sees it;
  expired        P counts one request whose KV blocks expired;
  accuracy_drop  D answers about a third of the questions wrong, the normal server none: rule (c) fails;
  disagg_floor   D answers every question wrong, the normal server none: (c) fails, not the floor;
  normal_dies    the normal server stops at start-up: no reference, the probe is inconclusive;
  failed_no_ref  D counts one failed NIXL transfer and the normal server stops at start-up: without the reference,
                 NIXL failed on its own measure, so the probe fails.
"""
import hashlib
import json
import os
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from prometheus_client import CollectorRegistry, Counter, Histogram, generate_latest

CASES = ("ok", "no_transfer", "failed", "absent", "floor", "trial_fail", "retry", "expired", "accuracy_drop",
         "disagg_floor", "normal_dies", "failed_no_ref")
WRONG = " The fake server got this one wrong.\n#### -1"
OTHER = " a lot of people work on it together."
LABELS = ["model_name", "engine"]


def _opt(argv, name, default=None):
    """The value given to `name` on vLLM's command line (`name value` or `name=value`), else default."""
    for i, a in enumerate(argv):
        if a == name and i + 1 < len(argv):
            return argv[i + 1]
        if a.startswith(name + "="):
            return a.split("=", 1)[1]
    return default


def _question(prompt):
    """The last question of a gsm8k prompt (lm-eval's doc_to_text: "Question: {{question}}\\nAnswer:")."""
    tail = prompt.rsplit("Question:", 1)[-1].strip()
    if tail.endswith("Answer:"):
        tail = tail[:-len("Answer:")]
    return tail.strip()


def _tokens(prompt):
    return max(1, len(prompt.split()))


class Metrics:
    """The counters the probe's rule reads, with vLLM 0.34.0's names, types and labels, created at start-up."""

    def __init__(self, served, nixl, failure_counter):
        self.registry = CollectorRegistry()
        values = [served, "0"]
        tokens = Counter("vllm:prompt_tokens_by_source", "Number of prompt tokens by source.", LABELS + ["source"],
                         registry=self.registry)
        self.tokens = {src: tokens.labels(*values, src)
                       for src in ("local_compute", "local_cache_hit", "external_kv_transfer")}
        success = Counter("vllm:request_success", "Count of successfully processed requests.",
                          LABELS + ["finished_reason"], registry=self.registry)
        self.success = {r: success.labels(*values, r) for r in ("stop", "length", "abort", "error", "repetition")}
        self.nixl = nixl
        self.failed = None
        if not nixl:
            return
        self.xfer = Histogram("vllm:nixl_xfer_time_seconds",
                              "Histogram of transfer duration for NIXL KV Cache transfers.", LABELS,
                              buckets=[0.005, 0.01, 0.025, 0.05, 0.075, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 5.0],
                              registry=self.registry).labels(*values)
        self.bytes = Histogram("vllm:nixl_bytes_transferred",
                               "Histogram of bytes transferred per NIXL KV Cache transfers.", LABELS,
                               buckets=[2 ** (10 + i) for i in range(1, 25, 2)], registry=self.registry).labels(*values)
        if failure_counter:
            self.failed = Counter("vllm:nixl_num_failed_transfers", "Number of failed NIXL KV Cache transfers.",
                                  LABELS, registry=self.registry).labels(*values)
        self.expired = Counter("vllm:nixl_num_kv_expired_reqs", "Number of requests that had their KV expire.",
                               LABELS, registry=self.registry).labels(*values)
        self.after_expiry = Counter("vllm:nixl_num_notifications_after_expiry",
                                    "Number of completion notifications for requests that were no longer tracked.",
                                    LABELS, registry=self.registry).labels(*values)


class Fake:
    def __init__(self, case, role, served, side_port):
        from datasets import load_dataset  # offline, from HF_HOME
        self.case, self.role, self.served, self.side_port = case, role, served, side_port
        test = load_dataset("openai/gsm8k", "main", split="test")
        self.answers = {row["question"].strip(): row["answer"] for row in test}
        self.metrics = Metrics(served, nixl=role in ("P", "D"), failure_counter=not (case == "absent" and role == "D"))
        self.lock = threading.Lock()
        self.once = {"failed": 1, "retry": 1, "expired": 1}

    def _once(self, event):
        """True the first time the event happens, False after."""
        with self.lock:
            if self.once.get(event, 0) > 0:
                self.once[event] -= 1
                return True
            return False

    def _answer(self, prompt):
        q = _question(prompt)
        ref = self.answers.get(q)
        if ref is None:
            return OTHER
        if self.case == "floor" or (self.case == "disagg_floor" and self.role == "D"):
            return WRONG
        if self.case == "accuracy_drop" and self.role == "D" and int(hashlib.md5(q.encode()).hexdigest(), 16) % 3 == 0:
            return WRONG
        return " " + ref

    def complete(self, req):
        """(HTTP status, body) for one /v1/completions request."""
        prompts = req.get("prompt")
        prompts = prompts if isinstance(prompts, list) else [prompts]
        n = sum(_tokens(p) for p in prompts)
        params = req.get("kv_transfer_params") or {}
        m = self.metrics
        extra = {}
        if self.role == "P" and params.get("do_remote_decode"):
            m.tokens["local_compute"].inc(max(n - 1, 0))  # P leaves the last token to D (Mamba)
            m.success["length"].inc()
            if self.case == "expired" and self._once("expired"):
                m.expired.inc()
            texts = ["x"] * len(prompts)
            extra["kv_transfer_params"] = {"do_remote_prefill": True, "do_remote_decode": False,
                                           "remote_block_ids": [0, 1], "remote_engine_id": "fake-prefill",
                                           "remote_request_id": str(uuid.uuid4()), "remote_host": "127.0.0.1",
                                           "remote_port": self.side_port, "tp_size": 1}
            finish = "length"
        else:
            if self.role == "D" and self.case == "trial_fail":
                m.success["error"].inc()
                return 500, {"error": {"message": "fake KV load failure", "type": "InternalServerError", "code": 500}}
            if (self.role == "D" and self.case == "retry" and any(_question(p) in self.answers for p in prompts)
                    and self._once("retry")):
                return 500, {"error": {"message": "fake failure, not counted", "type": "InternalServerError",
                                       "code": 500}}
            transfer = (self.role == "D" and params.get("do_remote_prefill") and params.get("remote_block_ids")
                        is not None and self.case != "no_transfer")
            if transfer:
                m.xfer.observe(0.004)
                m.bytes.observe(4 << 20)
                m.tokens["external_kv_transfer"].inc(max(n - 1, 0))
                m.tokens["local_compute"].inc(min(n, 1))
                if self.case in ("failed", "failed_no_ref") and self._once("failed"):
                    m.failed.inc()
            else:
                m.tokens["local_compute"].inc(n)
            texts = [self._answer(p) for p in prompts]
            m.success["stop"].inc()
            finish = "stop"
        out = sum(len(t.split()) for t in texts)
        return 200, dict({"id": "cmpl-" + uuid.uuid4().hex, "object": "text_completion", "created": int(time.time()),
                          "model": self.served,
                          "choices": [{"index": i, "text": t, "logprobs": None, "finish_reason": finish,
                                       "stop_reason": None} for i, t in enumerate(texts)],
                          "usage": {"prompt_tokens": n, "completion_tokens": out, "total_tokens": n + out}}, **extra)


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"  # keep-alive, as vLLM's server
    fake = None

    def log_message(self, fmt, *args):
        sys.stdout.write("%s %s\n" % (time.strftime("%H:%M:%S"), fmt % args))
        sys.stdout.flush()

    def _send(self, code, body, ctype="application/json"):
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):  # noqa: N802
        if self.path == "/v1/models":
            self._send(200, {"object": "list", "data": [{"id": self.fake.served, "object": "model",
                                                          "owned_by": "fake"}]})
        elif self.path == "/health":
            self._send(200, b"", "text/plain")
        elif self.path == "/metrics":
            self._send(200, generate_latest(self.fake.metrics.registry), "text/plain; version=0.0.4; charset=utf-8")
        else:
            self._send(404, {"detail": "Not Found"})

    def do_POST(self):  # noqa: N802
        body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        if self.path != "/v1/completions":
            self._send(404, {"detail": "Not Found"})
            return
        try:
            req = json.loads(body)
        except ValueError:
            self._send(400, {"error": {"message": "body is not JSON", "code": 400}})
            return
        code, out = self.fake.complete(req)
        self._send(code, out)


def main(argv):
    case = _opt(argv, "--case")
    if case not in CASES:
        raise SystemExit("--case must be one of %s" % ", ".join(CASES))
    port = int(_opt(argv, "--port"))
    served = _opt(argv, "--served-model-name", "super")
    kv = json.loads(_opt(argv, "--kv-transfer-config") or "null") or {}
    role = {"kv_producer": "P", "kv_consumer": "D", None: "normal"}.get(kv.get("kv_role"))
    if role is None:
        raise SystemExit("kv_role %r is not played by this fake server" % kv.get("kv_role"))
    ucx = (kv.get("kv_connector_extra_config") or {}).get("ucx_backend_params") or {}
    if role != "normal" and ucx.get("ucx_error_handling_mode") != "none":
        raise SystemExit("fake vLLM server: kv-transfer-config %s has no ucx_error_handling_mode none: NIXL "
                         "cannot open under gVisor, so this server stops" % json.dumps(kv))
    if case in ("normal_dies", "failed_no_ref") and role == "normal":
        raise SystemExit("fake vLLM server: case %s, the normal server stops at start-up" % case)
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)  # bound before the data load: a port in use fails now
    Handler.fake = Fake(case, role, served, int(os.environ.get("VLLM_NIXL_SIDE_CHANNEL_PORT", "5600")))
    print("fake vLLM server: case %s, role %s, port %d, %d gsm8k test questions, kv-transfer-config %s"
          % (case, role, port, len(Handler.fake.answers), json.dumps(kv) if kv else "none"), flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main(sys.argv[1:])
