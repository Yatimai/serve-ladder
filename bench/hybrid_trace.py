"""serve-ladder, step 2: the client plugin of the hybrid traffic.
No file of vLLM is changed. Our client command (modal_cost.CLIENT) imports this
module and calls install() before vLLM's own `main()`: install() puts a subclass of vLLM's TimedTrace in its place in
the module vllm.benchmarks.datasets.datasets, where get_samples() looks it up when it is called (vLLM 0.34.0,
datasets.py:2285 to 2294). The subclass runs vLLM's own sample() unchanged (arrival times x m, output lengths,
request ids, and the prompts of random tokens drawn from the hash ids), then, when the environment variable
SERVE_LADDER_TEXT_SET names a text set (fill_texts.py), replaces the prompt of the request of trace line i by the
token ids of line i of the set, after checking that its length is the trace's input length (and vLLM's own prompt
length); the prompt goes out as token ids, so the server counts exactly that length. Nothing else changes: the clock,
ignore_eos, max_tokens, the sends and the result files stay vLLM's.
The proof lines, on the client's standard output (its log), read by the container after each level:
  with a set:    "hybrid_trace: set md5 <md5 of the file read>, lines read <n>, prompts replaced <n> of <n> requests,
                  md5 of the prompts sent <md5>" (the md5 of the prompts sent is the md5 of the lines
                  json.dumps(ids, separators=(",", ":")) + "\\n" of the token-id lists put in the requests, in order,
                  so the container can compare it with the set's first n lines);
  without a set: "hybrid_trace: no set, 0 prompts replaced, <n> requests" (a level of random tokens: the two levels of
                  the gap's random prompts).
A set that is named but cannot be read, is too short, or has a line of another length stops the client with an error
(never a silent fallback to random tokens).
"""
import gzip
import hashlib
import json
import os
import sys

ENV_SET = "SERVE_LADDER_TEXT_SET"
PREFIX = "hybrid_trace:"


def md5_file(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def replace_prompts(requests, trace_lines, label_input_length, path=None, out=None):
    """Replace the prompt of request i by line i of the set named by path (or by SERVE_LADDER_TEXT_SET); print the
    proof line; return the requests."""
    out = out or sys.stdout
    path = os.environ.get(ENV_SET) if path is None else path
    if not path:
        print("%s no set, 0 prompts replaced, %d requests" % (PREFIX, len(requests)), file=out, flush=True)
        return requests
    file_md5 = md5_file(path)  # raises if the set cannot be read: the client stops
    sent = hashlib.md5()
    replaced = 0
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for i, req in enumerate(requests):
            line = f.readline()
            if not line:
                raise ValueError("%s the set %s has %d lines, %d requests" % (PREFIX, path, i, len(requests)))
            ids = json.loads(line)
            want = json.loads(trace_lines[i])[label_input_length]
            if not isinstance(ids, list) or len(ids) != want or req.prompt_len != want:
                raise ValueError("%s set line %d: %s token ids, trace input length %d, vLLM's prompt length %d"
                                 % (PREFIX, i, len(ids) if isinstance(ids, list) else "no list of", want,
                                    req.prompt_len))
            req.prompt = ids
            req.prompt_len = len(ids)
            sent.update(json.dumps(ids, separators=(",", ":")).encode() + b"\n")
            replaced += 1
    print("%s set md5 %s, lines read %d, prompts replaced %d of %d requests, md5 of the prompts sent %s"
          % (PREFIX, file_md5, replaced, replaced, len(requests), sent.hexdigest()), file=out, flush=True)
    return requests


def install():
    """Put the subclass in place of vLLM's TimedTrace (once); return it."""
    import vllm.benchmarks.datasets.datasets as vllm_datasets
    base = vllm_datasets.TimedTrace
    if getattr(base, "serve_ladder_hybrid", False):
        return base

    class TimedTraceWithTexts(base):
        serve_ladder_hybrid = True

        def sample(self, *args, **kwargs):
            requests = super().sample(*args, **kwargs)
            return replace_prompts(requests, self.data, self.label_input_length)

    vllm_datasets.TimedTrace = TimedTraceWithTexts
    return TimedTraceWithTexts
