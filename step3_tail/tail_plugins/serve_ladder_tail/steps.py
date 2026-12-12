"""serve-ladder step3_tail: the engine add-on, a general plugin of vLLM (entry point vllm.general_plugins), which
vLLM loads in each of its processes. It acts only when the environment variable SERVE_LADDER_TAIL_DIR names a folder,
and writes only from the process that schedules the steps (the engine core). vLLM's files are not changed: when loaded,
the plugin wraps, in memory, methods of vLLM 0.34.0 (commit 62d4bc3c), at class level, so that it holds whether the
engine core process was forked (it then inherits the wrapped classes) or spawned (it loads the plugin itself, at the top
of EngineCore.__init__, before any step):
  preprocess_add_request         the engine's input thread prepares each new request (the Request object, its block
                                 hashes) while the main thread runs the steps: the times of its start and end (i0, i1)
                                 go to the request's "a" line (with one GPU per copy, the
                                 main thread takes new requests only between two steps, so i1 to t is engine wait);
  Scheduler.add_request          a line {"a": number, "id": internal name, "t": time, "p": prompt tokens, "i0", "i1"}:
                                 the moment the request entered the scheduler's queue, the number used for it in the
                                 step lines, and the input thread's times;
  Scheduler.schedule             the step's scheduling times (s0, s1), the queue lengths after it (nw waiting, nr
                                 running), and, for each request of the step, [number, tokens scheduled in the step,
                                 tokens computed before the step, prompt tokens];
  the executors' execute_model   the launch of the step (e0, e1) and of its sampling (p0, p1) (UniProcExecutor, one GPU
  and sample_tokens              per copy, and MultiprocExecutor); with asynchronous scheduling these calls return
                                 before the GPU has finished;
  _wait_for_output               the wait for a step's result (w0, w1), wrapped in every engine class that defines its
                                 own (EngineCoreProc, the engine core process of vllm serve, and EngineCore): with a
                                 queue of two steps, the result of step N is awaited after step N+1 is launched, so
                                 w1 is the moment N's result is in hand, at or after the moment the GPU finished it.
                                 With the one-GPU executor the wait is a plain future.result(); EngineCoreProc also
                                 handles new requests during the wait when the future can be polled (MultiprocExecutor,
                                 two-GPU setups), and w0-w1 then holds that CPU time too;
  Scheduler.update_from_output   the end of the step's bookkeeping (u0, u1); the step's line is written then.
With one GPU per copy (UniProcExecutor, whose execute_model and sample_tokens run in the engine core's thread, on the
compute stream), CUDA events time each step on the GPU's stream (the method vLLM merged after 0.34.0,
#61690, and SGLang's): D_k recorded just before execute_model, P_k when vLLM starts the forward pass inside it (where
vLLM 0.34.0 calls StepTimingCollector.forward_start, model_runner.py:2116, a method the plugin wraps at the first
step; P_k is recorded only while our execute_model runs), F_k just after sample_tokens returns; never synchronized,
they are read later with query() and elapsed_time() when the plugin sees F_k complete (it looks at each
update_from_output, after u1). A line {"g": k,
"busy": ms from D_k to F_k, "fwd": ms from P_k to F_k (null without P_k), "idle": ms from the previous F to D_k (the
GPU waiting for the CPU between two steps; null for the first), "empty": whether that previous F was already complete
when D_k was recorded, "seen": time.monotonic() when F_k was seen complete}. The g lines come in the order of k, but
not always after their step's line: when the GPU finishes step k before the bookkeeping of step k-1 ends, the g line
of k comes first; join them on k. busy is the time on the stream between the two events, not the kernels' busy time:
it holds every gap where the GPU waited for the CPU inside the step, so the part of the step's preparation on the CPU
(inputs, attention and Mamba metadata, before the forward) that the GPU could not overlap, all of it when "empty" is
true; busy - fwd is the stream's time from D_k to P_k: the CPU's preparation where the GPU waited for it, and also
GPU work queued before the forward (copies to the GPU, small preparation kernels, the Mamba state copies of the
"align" mode), so it is not CPU time alone; fwd too holds the kernels that vLLM 0.34.0's
sample_tokens launches after the sampling, before it returns (postprocess_sampled, model_runner.py:2350: the step's
bookkeeping), and the gaps where the GPU waited for the CPU from P_k to F_k: inside the forward, before the sampling
and after it. A step without sampling gets no "g" line. A CUDA error drops the
step's "g" line, except an error at the record of P_k, which only leaves its fwd null; if it hit the record of D_k
or F_k, the next step's idle and empty are null. If vLLM's class is not found at the first step, fwd stays null in
this process and nothing is counted; if it cannot be wrapped, that error is counted. "err", on every g line written
after the first error, is the number of these errors the plugin has met so far in this process. The plugin's own
calls fall inside the times: e0 to e1 holds the record of D_k (and P_k), the record of F_k comes after p1, the
reading after u1; they are not timed apart (the A/B measures their whole effect). Durations
come from the GPU's clock, times from the CPU's: only durations are compared.
A step line: {"k": rank of the step, "s0", "s1", "e0", "e1", "p0", "p1", "w0", "w1", "u0", "u1", "nw", "nr", "tok":
tokens of the step, "r": [[number, scheduled, computed before, prompt], ...]}; a time is absent when its call did not
happen for that step. nw is len(Scheduler.waiting): the requests waiting for a KV transfer (only with a KV connector,
none here) are not in it. Times: time.monotonic() (CLOCK_MONOTONIC under Linux, the clock of the client's
time.perf_counter()); a line {"c": {wall, mono, perf}} at most once a second bridges the clocks. The first line
{"h": ...} holds the process, the GPU (CUDA_VISIBLE_DEVICES), vLLM's version, the scheduler's class and
async_scheduling as the engine read them, the KV block size, the Mamba block size and cache mode, the step budget
(max_num_batched_tokens) and whether the prefix cache is on (the chunks the "align" mode shortens), and the md5 of
this file, the three clocks read together ("clock"), the executor and engine classes wrapped ("executors", "engines"),
and "cuda_events": whether torch.cuda.Event was found (the events are recorded only through UniProcExecutor: with
MultiprocExecutor, no "g" line); a line {"engine": ...} gives the engine's batch queue size at its first wait. One
file per engine core process: steps_gpu<CUDA_VISIBLE_DEVICES>_pid<pid>.jsonl.
"""
import os
import sys
import time

from serve_ladder_tail.writer import LineWriter, clocks, file_md5, out_dir

STATE = {"writer": None, "numbers": {}, "pending": {}, "last_exec": None, "last_wait": None, "rank": 0,
         "engine_written": False, "prep": {}, "last_ev": None, "prev_f": None, "evq": None, "ev_errors": 0,
         "in_exec": None}


def _number(req_id):
    return STATE["numbers"].get(req_id, -1)


def _writer(folder, scheduler, header_extra):
    if STATE["writer"] is None:
        gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "none").replace(",", "-")
        STATE["writer"] = LineWriter(os.path.join(folder, "steps_gpu%s_pid%d.jsonl" % (gpu, os.getpid())))
        config = getattr(scheduler, "scheduler_config", None)
        cache = getattr(scheduler, "cache_config", None)
        head = {"pid": os.getpid(), "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
                "plugin_md5": file_md5(__file__), "scheduler_class": type(scheduler).__name__,
                "async_scheduling": getattr(config, "async_scheduling", "unknown"),
                "max_num_batched_tokens": getattr(config, "max_num_batched_tokens", None),
                "block_size": getattr(cache, "block_size", None),
                "mamba_block_size": getattr(cache, "mamba_block_size", None),
                "mamba_cache_mode": str(getattr(cache, "mamba_cache_mode", None)),
                "enable_prefix_caching": getattr(cache, "enable_prefix_caching", None), "clock": clocks()}
        head.update(header_extra or {})
        STATE["writer"].put({"h": head})
    return STATE["writer"]


def _poll_events(writer, mono):
    """Write a "g" line for each step whose F event is complete, in the steps' order; never wait for the GPU."""
    q = STATE["evq"]
    while q:
        k, ev = q[0]
        try:
            if not ev["F"].query():
                return
            busy = ev["D"].elapsed_time(ev["F"])
            idle = ev["prev_f"].elapsed_time(ev["D"]) if ev["prev_f"] is not None else None
            fwd = ev["P"].elapsed_time(ev["F"]) if ev.get("P") is not None else None
        except Exception:  # noqa: BLE001  a CUDA error drops the record, never the step
            q.popleft()
            STATE["ev_errors"] += 1
            continue
        q.popleft()
        line = {"g": k, "busy": busy, "fwd": fwd, "idle": idle, "empty": ev["empty"], "seen": mono()}
        if STATE["ev_errors"]:
            line["err"] = STATE["ev_errors"]
        writer.put(line)


def install(scheduler_cls, engine_classes, executor_classes, folder, header_extra=None, cuda_event=None,
            event_classes=(), timing_classes=()):
    """Wrap the methods of the given classes (vLLM's, or a test's stand-ins), once per process. For each engine class,
    the _wait_for_output and the preprocess_add_request defined in its own body are wrapped (a method only inherited
    is wrapped in its owner class). cuda_event (torch.cuda.Event, or a test's stand-in) and event_classes (the
    executors whose calls run in the engine's thread) turn the CUDA events on; timing_classes (the classes whose
    forward_start vLLM calls just before the forward, or a function that returns them, called at the first step)
    adds P_k."""
    import collections
    STATE["evq"] = collections.deque()
    if getattr(scheduler_cls, "_serve_ladder_tail", False):
        return
    scheduler_cls._serve_ladder_tail = True
    mono = time.monotonic

    orig_add = scheduler_cls.add_request

    def add_request(self, request, *a, **k):
        t = mono()
        out = orig_add(self, request, *a, **k)
        num = len(STATE["numbers"])
        STATE["numbers"][request.request_id] = num
        line = {"a": num, "id": request.request_id, "t": t, "p": request.num_prompt_tokens}
        prep = STATE["prep"].pop(request.request_id, None)  # set by the input thread (dict operations: atomic)
        if prep is not None:
            line["i0"], line["i1"] = prep
        _writer(folder, self, header_extra).put(line)
        return out

    orig_schedule = scheduler_cls.schedule

    def schedule(self, *a, **k):
        t0 = mono()
        out = orig_schedule(self, *a, **k)
        t1 = mono()
        reqs = []
        for req_id, n in out.num_scheduled_tokens.items():
            req = self.requests.get(req_id)
            if req is None:
                reqs.append([_number(req_id), n, None, None])
            else:  # num_computed_tokens already counts this step's tokens (Scheduler._update_after_schedule)
                reqs.append([_number(req_id), n, req.num_computed_tokens - n, req.num_prompt_tokens])
        rec = {"k": STATE["rank"], "s0": t0, "s1": t1, "nw": len(self.waiting), "nr": len(self.running),
               "tok": out.total_num_scheduled_tokens, "r": reqs}
        STATE["rank"] += 1
        STATE["pending"][id(out)] = (out, rec)  # the reference keeps the id from being reused before the pop
        return out

    orig_update = scheduler_cls.update_from_output

    def update_from_output(self, scheduler_output, model_output, *a, **k):
        t0 = mono()
        out = orig_update(self, scheduler_output, model_output, *a, **k)
        t1 = mono()
        entry = STATE["pending"].pop(id(scheduler_output), None)
        if entry is not None and entry[0] is scheduler_output:
            rec = entry[1]
            if STATE["last_wait"] is not None:  # the wait just before, in the same thread, was for this step
                rec["w0"], rec["w1"] = STATE["last_wait"]
                STATE["last_wait"] = None
            rec["u0"], rec["u1"] = t0, t1
            _writer(folder, self, header_extra).put(rec)
        if STATE["evq"]:
            _poll_events(_writer(folder, self, header_extra), mono)
        return out

    for cls in engine_classes:
        if "preprocess_add_request" in cls.__dict__:
            def preprocess_add_request(self, request, *a, _orig=cls.__dict__["preprocess_add_request"], **k):
                t0 = mono()
                out = _orig(self, request, *a, **k)
                STATE["prep"][request.request_id] = (t0, mono())  # read by add_request, in the main thread
                return out

            cls.preprocess_add_request = preprocess_add_request
        if "_wait_for_output" not in cls.__dict__:
            continue

        def _wait_for_output(self, future, _orig=cls.__dict__["_wait_for_output"]):
            t0 = mono()
            out = _orig(self, future)
            STATE["last_wait"] = (t0, mono())
            if not STATE["engine_written"] and STATE["writer"] is not None:
                STATE["engine_written"] = True
                STATE["writer"].put({"engine": {"batch_queue_size": getattr(self, "batch_queue_size", None),
                                                "engine_class": type(self).__name__}})
            return out

        cls._wait_for_output = _wait_for_output

    timing = {"done": False}

    def wrap_forward_start():  # at the first step, where vLLM has imported the class (the engine core only)
        timing["done"] = True
        for cls in (timing_classes() if callable(timing_classes) else timing_classes):
            def forward_start(self, *a, _orig=cls.forward_start, **k):  # vLLM calls it just before the forward
                ev = STATE["in_exec"]
                if ev is not None:
                    try:
                        ev["P"] = cuda_event(enable_timing=True)
                        ev["P"].record()
                    except Exception:  # noqa: BLE001
                        ev["P"] = None
                        STATE["ev_errors"] += 1
                return _orig(self, *a, **k)

            cls.forward_start = forward_start

    for cls in executor_classes:
        orig_exec, orig_sample = cls.execute_model, cls.sample_tokens
        events = cuda_event is not None and cls in event_classes

        def execute_model(self, scheduler_output, *a, _orig=orig_exec, _events=events, **k):
            t0 = mono()
            ev = None
            if _events:
                if not timing["done"]:
                    try:
                        wrap_forward_start()
                    except Exception:  # noqa: BLE001  without it, no "fwd"
                        STATE["ev_errors"] += 1
                try:
                    prev_f = STATE["prev_f"]
                    ev = {"D": cuda_event(enable_timing=True), "prev_f": prev_f,
                          "empty": bool(prev_f.query()) if prev_f is not None else None}
                    ev["D"].record()
                except Exception:  # noqa: BLE001
                    ev = None
                    STATE["ev_errors"] += 1
                    STATE["prev_f"] = None  # the next step's idle would span this step's work: unknown
            STATE["in_exec"] = ev  # read by the forward_start wrapper, only during this call
            try:
                out = _orig(self, scheduler_output, *a, **k)
            finally:
                STATE["in_exec"] = None
            entry = STATE["pending"].get(id(scheduler_output))
            if entry is not None and entry[0] is scheduler_output:
                entry[1]["e0"], entry[1]["e1"] = t0, mono()
                STATE["last_exec"] = entry[1]
                STATE["last_ev"] = (entry[1]["k"], ev) if ev is not None else None
            return out

        def sample_tokens(self, *a, _orig=orig_sample, _events=events, **k):
            t0 = mono()
            out = _orig(self, *a, **k)
            rec = STATE["last_exec"]
            if rec is not None and "p0" not in rec:
                rec["p0"], rec["p1"] = t0, mono()
            if _events and STATE["last_ev"] is not None:
                k_ev, ev = STATE["last_ev"]
                STATE["last_ev"] = None
                try:
                    ev["F"] = cuda_event(enable_timing=True)
                    ev["F"].record()
                    STATE["evq"].append((k_ev, ev))
                    STATE["prev_f"] = ev["F"]
                except Exception:  # noqa: BLE001
                    STATE["ev_errors"] += 1
                    STATE["prev_f"] = None  # the next step's idle would span this step's work: unknown
            return out

        cls.execute_model, cls.sample_tokens = execute_model, sample_tokens

    scheduler_cls.add_request = add_request
    scheduler_cls.schedule = schedule
    scheduler_cls.update_from_output = update_from_output


def register():
    """vLLM's entry point: install only when SERVE_LADDER_TAIL_DIR is set; never stop vLLM if it fails (the process
    then writes no step file, and plugin_errors_pid<pid>.txt says why)."""
    folder = out_dir()
    if folder is None:
        return
    try:
        import vllm
        from vllm.v1.core.sched.scheduler import Scheduler
        from vllm.v1.engine.core import EngineCore, EngineCoreProc
        from vllm.v1.executor.uniproc_executor import UniProcExecutor
        executors = [UniProcExecutor]
        try:  # only the setups over two GPUs use it; its absence must not cost the one-GPU copies their lines
            from vllm.v1.executor.multiproc_executor import MultiprocExecutor
            executors.append(MultiprocExecutor)
        except Exception:  # noqa: BLE001
            pass
        engines = [c for c in (EngineCore, EngineCoreProc)
                   if "_wait_for_output" in c.__dict__ or "preprocess_add_request" in c.__dict__]
        try:
            import torch
            cuda_event = torch.cuda.Event
        except Exception:  # noqa: BLE001  no events: the header says so
            cuda_event = None

        def timing():  # vLLM 0.34.0's StepTimingCollector, read where the model runner imported it
            cls = getattr(sys.modules.get("vllm.v1.worker.gpu.async_utils"), "StepTimingCollector", None)
            return (cls,) if cls is not None and "forward_start" in cls.__dict__ else ()
        install(Scheduler, engines, executors, folder, {"vllm_version": getattr(vllm, "__version__", None),
                                                        "executors": [c.__name__ for c in executors],
                                                        "engines": [c.__name__ for c in engines],
                                                        "cuda_events": cuda_event is not None},
                cuda_event=cuda_event, event_classes=(UniProcExecutor,), timing_classes=timing)
    except Exception as e:  # noqa: BLE001
        with open(os.path.join(folder, "plugin_errors_pid%d.txt" % os.getpid()), "a") as f:
            f.write("steps plugin not installed: %r\n" % (e,))
