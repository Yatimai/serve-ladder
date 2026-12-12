"""step2_cost: the commands the launcher sends, for each published run, against those the run folders recorded.

For each container, modal_cost.run runs on the PC, without Modal and without a GPU, on the settings given (a run
folder's settings.json, or a publishable copy's run_summary.json, whose schedule names its blocks). Real: run(),
Block.start (the servers' and the router's commands), Block.run, Block.level, Block._client, search.py. Fake: the
volume (a folder), the processes (Popen keeps each command and its variables and starts nothing; the servers answer at
once; the start checks pass; the real Block.stop, which ends process groups, never runs), nvidia-smi, the clock, the
inputs' check, the plugin's proof check, and the client: it keeps its command and variables, and writes a result in
which the level holds or fails as the run folder recorded for that level, in the order of the block (so that the
search takes the same path as on the machine); a level the run folders did not record holds.
Then, for each block of kind search, margin or exit, in the order of the schedule, the test compares what the
launcher sent with expected_commands.json (written by expected_commands.py from the run folders):
- the block's kind, its gap, and whether it ran;
- each server's options, read the way vLLM reads its command ("--x-y v" as x_y: v, a flag as true, the model as
  model and model_tag, the served name as a list), with vLLM's "non-default args" line of each server's log;
- the router: its address, its workers, its policy (power_of_two read as PowerOfTwo), with its "Starting router" line;
- each level of kind search or long, in order: name (place and speed), kind, speed, duration, number of requests,
  traffic, verdict, text set (place, file, md5, and the file the client's variable names), and the client's command,
  character for character, with the interpreter written {python} and the block's result folder {block} (the test
  checks that it is the block's own folder).
Last, the recorded verdicts against the published results: for each long level whose per-request results are next to
the expected commands (in a publishable copy: <block's folder>/<level>.json), the holding rule applied here to those
results (search.count_over, search.holds) gives the recorded verdict; a container with no such file fails the check.
Planted defects, each must be seen: a client option changed (--metric-percentiles), a server option dropped, the
router's policy changed, the margin's two loads swapped, the text set of the next place, a verdict of the search
flipped in the fake client, the holding rule allowing one more request over a limit.
Usage: python3 -I -B test_commands.py <trace.jsonl> <empty work dir> <expected_commands.json> <settings> [...]
       (one pair per container, in order, each expected_commands.json read in its container's folder of the copy;
       --dump <file> before them writes every command and variable seen; exit code 0 if every check holds)
"""
import copy
import json
import os
import re
import subprocess as real_sp
import sys
import time as real_time
import types

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import modal_cost as mc  # noqa: E402
import search  # noqa: E402

COMPARED = ("search", "margin", "exit")  # the kinds of the blocks compared
COUNTED = ("search", "long")  # the kinds of the levels compared
REAL = {"start": mc.Block.start, "_base": mc.Block._base, "_text_set": mc.Block._text_set}


class NoRootDirs:
    """os for modal_cost, but the copies' HOME folders (/root/copy<i>, in the container) are not made on the PC."""

    def __getattr__(self, name):
        return getattr(os, name)

    @staticmethod
    def makedirs(path, exist_ok=False):
        if not str(path).startswith("/root/"):
            os.makedirs(path, exist_ok=exist_ok)


class Clock:
    def __init__(self):
        self.t = 1_800_000_000.0

    def time(self):
        return self.t

    def sleep(self, x):
        self.t += x

    def strftime(self, fmt, t=None):
        return real_time.strftime(fmt, real_time.localtime(self.t if t is None else t))


class Harness:
    """modal_cost.run with fake processes; events: every command sent, with its variables and its block."""

    def __init__(self, work, trace_path):
        self.work, self.trace_path, self.events, self.block, self.verdicts = work, trace_path, [], None, {}
        self.flip = None  # a planted defect: (block index, level index) whose verdict the fake client flips
        harness = self
        trace = mc._trace_times(trace_path)
        mc._trace_times = lambda path: trace
        real_within = mc.bench._requests_within
        mc.bench._requests_within = lambda path, m, seconds: real_within(trace_path, m, seconds)
        mc.bench._wait_healthy = lambda *a, **k: True
        mc.bench._sampler = lambda *a, **k: None
        mc.RESULTS = types.SimpleNamespace(reload=lambda: None, commit=lambda: None)
        mc.time = Clock()
        mc.cpu_fingerprint = lambda: 0.3
        mc._raise_open_files = lambda: "patched"
        mc._check_inputs = lambda s: ({"trace_md5": "patched", "models": {}, "texts": {}}, [])
        mc.plugin_proof = lambda log_text, text_set, n: {"ok": True, "lines": []}
        mc.Block._start_checks = lambda self: None
        mc.os = NoRootDirs()

        class FakePopen:
            def __init__(self, cmd, **kw):
                harness.events.append({"block": harness.block.k, "what": "process", "cmd": list(cmd),
                                       "env": harness.env_of(kw.get("env"))})
                if cmd[0] == "nvidia-smi" and "-f" in cmd:
                    with open(cmd[cmd.index("-f") + 1], "w") as f:
                        f.write("")
                self.pid = None

            def poll(self):
                return None

        def fake_run(cmd, **kw):
            if cmd[0] == "nvidia-smi":
                if "memory.used" in cmd[1]:
                    return types.SimpleNamespace(stdout="0, 5\n1, 5\n", returncode=0)
                return types.SimpleNamespace(stdout="0, GPU-0, NVIDIA B200\n1, GPU-1, NVIDIA B200\n", returncode=0)
            return harness.client(cmd, kw)

        mc.subprocess = types.SimpleNamespace(run=fake_run, TimeoutExpired=real_sp.TimeoutExpired, Popen=FakePopen,
                                              STDOUT=real_sp.STDOUT)

        def start(block):
            harness.block = block
            harness.queue = list(harness.verdicts.get(harness.position(block), []))
            return REAL["start"](block)

        def stop(block):  # never the real stop: it ends process groups
            for log in block.logs:
                log.close()
        mc.Block.start, mc.Block.stop = start, stop

    @staticmethod
    def env_of(env):
        """The variables the launcher sets (those that differ from this process's own)."""
        if env is None:
            return {}
        return {k: v for k, v in sorted(env.items()) if os.environ.get(k) != v}

    def position(self, block):
        """The block's place among the compared blocks of its schedule (None for another kind)."""
        compared = [k for k, spec in enumerate(block.s["schedule"]) if spec["kind"] in COMPARED]
        return compared.index(block.k) if block.k in compared else None

    def client(self, cmd, kw):
        a = dict(zip(cmd, cmd[1:]))
        name, n = a["--result-filename"][:-5], int(a["--num-prompts"])
        self.events.append({"block": self.block.k, "what": "client", "cmd": list(cmd), "env": self.env_of(kw["env"])})
        holds = True
        if name.startswith("level_") and self.queue:
            holds = self.queue.pop(0)
            if self.flip == (self.position(self.block), len(self.verdicts[self.position(self.block)])
                             - len(self.queue) - 1):
                holds = not holds
        tr = mc.TRACE
        ins, outs = [t["input_length"] for t in tr[:n]], [t["output_length"] for t in tr[:n]]
        ttft = 0.3 if holds else 0.6  # every request over 450 ms when the level fails
        res = {"errors": [""] * n, "input_lens": ins, "output_lens": outs,
               "start_times": [1000.0 + (t["timestamp"] - tr[0]["timestamp"]) * float(
                   a["--timed-trace-sec-multiplier"]) for t in tr[:n]],
               "completed": n, "ttfts": [ttft] * n, "latencies": [ttft + 0.03 * max(0, o - 1) for o in outs],
               "p99_ttft_ms": ttft * 1000, "p99_tpot_ms": 30.0, "duration": 100.0, "total_output_tokens": sum(outs),
               "total_input_tokens": sum(ins), "output_throughput": 1.0, "request_throughput": 1.0}
        with open(os.path.join(a["--result-dir"], name + ".json"), "w") as f:
            json.dump(res, f)
        return types.SimpleNamespace(returncode=0)

    def run(self, s, expected, label):
        """One container: returns its state and the folder of its blocks."""
        self.events, self.verdicts = [], {i: [lv["holds"] for lv in b.get("levels", [])]
                                          for i, b in enumerate(expected["blocks"])}
        root = os.path.join(self.work, label)
        os.makedirs(root)
        mc.RESULTS_DIR, mc.LOCAL = os.path.join(root, "results"), os.path.join(root, "local")
        mc.router_version = lambda: s["router"]["version"]
        run_id = "test_" + label
        mc.run.local(s, run_id)
        with open(os.path.join(mc.RESULTS_DIR, "runs", run_id, "state.json")) as f:
            state = json.load(f)
        return state, os.path.join(mc.RESULTS_DIR, "runs", run_id)


def settings_from(path):
    """A run folder's settings.json, or a copy's run_summary.json (its "settings", the blocks' names dropped); the
    container's time limit, which is not a setting of the result, is set high when absent."""
    with open(path) as f:
        data = json.load(f)
    s = copy.deepcopy(data.get("settings", data))
    s["schedule"] = [{k: v for k, v in spec.items() if k != "block"} for spec in s["schedule"]]
    s.setdefault("timeout_s", 10 ** 6)
    s.setdefault("name", "test")
    return s


def read_like_vllm(cmd):
    """A server's command ("vllm serve <model> --x-y v ... --flag") as vLLM's "non-default args" line names it."""
    out = {"model_tag": cmd[2], "model": cmd[2]}
    i = 3
    while i < len(cmd):
        key = cmd[i][2:].replace("-", "_")
        if i + 1 < len(cmd) and not cmd[i + 1].startswith("--"):
            value, i = cmd[i + 1], i + 2
            value = int(value) if re.fullmatch(r"-?[0-9]+", value) else value
        else:
            value, i = True, i + 1
        out[key] = [value] if key == "served_model_name" else value
    return out


def router_of(cmd):
    a = dict(zip(cmd, cmd[1:]))
    return {"address": "%s:%s" % (a["--host"], a["--port"]),
            "workers": cmd[cmd.index("--worker-urls") + 1:],
            "policy": "".join(w.capitalize() for w in a["--policy"].split("_"))}


def command_text(cmd, block_dir):
    """The client's command as its log writes it, the interpreter written {python}, the block's folder {block}."""
    text = " ".join(cmd[1:])
    mark = " --result-dir %s " % block_dir
    if mark not in text:
        return None  # not the block's own folder
    return "{python} " + text.replace(mark, " --result-dir {block} ")


def compare(s, expected, state, folder, events):
    """The differences between what the launcher sent and what the run folder recorded ([] when none)."""
    bad = []
    compared = [k for k, spec in enumerate(s["schedule"]) if spec["kind"] in COMPARED]
    if len(compared) != len(expected["blocks"]):
        return ["%d blocks compared, %d recorded" % (len(compared), len(expected["blocks"]))]
    for k, want in zip(compared, expected["blocks"]):
        spec, where = s["schedule"][k], want["folder"]
        ran = k in state.get("blocks_done", [])
        if (spec["kind"], bool(spec.get("gap")), ran) != (want["kind"], want["gap"], want["ran"]):
            bad.append("%s: kind, gap, ran %s, recorded %s" % (where, (spec["kind"], bool(spec.get("gap")), ran),
                                                               (want["kind"], want["gap"], want["ran"])))
            continue
        if not ran:
            continue
        name = "block_%02d_%s" % (k, spec["setup"])
        mine = [e for e in events if e["block"] == k]
        servers = [read_like_vllm(e["cmd"]) for e in mine if e["what"] == "process" and e["cmd"][:2] == ["vllm",
                                                                                                         "serve"]]
        if servers != want["servers"]:
            bad.append("%s: server options differ" % where)
        routers = [router_of(e["cmd"]) for e in mine if e["what"] == "process" and e["cmd"][0] == "vllm-router"]
        if routers != ([want["router"]] if want["router"] else []):
            bad.append("%s: router differs: %s" % (where, routers))
        with open(os.path.join(folder, name, "summary.json")) as f:
            levels = [lv for lv in json.load(f)["steps"]["levels"] if lv["kind"] in COUNTED]
        clients = {e["cmd"][e["cmd"].index("--result-filename") + 1][:-5]: e for e in mine if e["what"] == "client"}
        if len(levels) != len(want["levels"]):
            bad.append("%s: %d levels, %d recorded" % (where, len(levels), len(want["levels"])))
        for lv, w in zip(levels, want["levels"]):
            got = {"name": lv["name"], "kind": lv["kind"], "traffic": lv["traffic"], "sec_multiplier":
                   lv["sec_multiplier"], "seconds": lv["seconds"], "num_prompts": lv["num_prompts"],
                   "holds": lv["holds"], "text_set": lv["text_set"]}
            ev = clients.get(lv["name"])
            got["command"] = command_text(ev["cmd"], os.path.join(mc.LOCAL, name)) if ev else None
            path = (ev or {}).get("env", {}).get(mc.TEXT_SET_ENV)
            if (os.path.basename(path) if path else None) != (w["text_set"] or {}).get("file"):
                bad.append("%s/%s: the client's text set variable %s" % (where, lv["name"], path))
            for key, value in got.items():
                if value != w[key]:
                    bad.append("%s/%s: %s differs" % (where, w["name"], key))
    return bad


def verdicts_from_results(expected_path, expected, slo):
    """(levels compared, differences): for each long level whose per-request results are next to the expected
    commands (<block's folder>/<level>.json), the verdict the holding rule gives here on those results, against the
    recorded one."""
    root = os.path.dirname(os.path.abspath(expected_path))
    n, bad = 0, []
    for block in expected["blocks"]:
        for lv in block.get("levels", []):
            path = os.path.join(root, block["folder"], lv["name"] + ".json")
            if lv["kind"] != "long" or not os.path.exists(path):
                continue
            with open(path) as f:
                result = json.load(f)
            n += 1
            if search.holds(search.count_over(result, slo), slo, "long") is not lv["holds"]:
                bad.append("%s/%s: recorded %s" % (block["folder"], lv["name"], lv["holds"]))
    return n, bad


def main():
    args = sys.argv[1:]
    dump = None
    if args[:1] == ["--dump"]:
        dump, args = args[1], args[2:]
    trace_path, work, pairs = args[0], args[1], args[2:]
    if len(pairs) < 2 or len(pairs) % 2 or os.listdir(work):
        raise SystemExit("usage: test_commands.py [--dump <file>] <trace.jsonl> <empty work dir> "
                         "<expected_commands.json> <settings> [...]")
    harness = Harness(work, trace_path)
    machines, paths = [], pairs[0::2]
    for i in range(0, len(pairs), 2):
        with open(pairs[i]) as f:
            machines.append((json.load(f), settings_from(pairs[i + 1])))
    checks, seen = [], {}

    def go(label, s, expected):
        state, folder = harness.run(s, expected, label)
        return compare(s, expected, state, folder, harness.events), harness.events

    for i, (expected, s) in enumerate(machines, start=1):
        bad, events = go("container_%d" % i, s, expected)
        seen["container_%d" % i] = events
        checks.append(("container %d (%s): every compared block and level as recorded" % (i, expected["run_id"]),
                       not bad, bad[:6]))

    # planted defects, each on the first container: the comparison must see it
    expected, s = machines[0]
    margin = next((i for i, b in enumerate(expected["blocks"]) if b["kind"] == "margin" and b["ran"]), None)

    def planted(label, setup, undo, s=s):
        setup()
        try:
            bad, _ = go("planted_%d" % (len(checks) + 1), s, expected)
        finally:
            undo()
        checks.append(("planted defect seen: " + label, bool(bad), bad[:2]))

    def base_changed(self):
        cmd = REAL["_base"](self)
        cmd[cmd.index("--metric-percentiles") + 1] = "50,90"
        return cmd

    def next_set(self, place, n):
        return REAL["_text_set"](self, place + 1, n)
    planted("a client option changed", lambda: setattr(mc.Block, "_base", base_changed),
            lambda: setattr(mc.Block, "_base", REAL["_base"]))
    planted("the text set of the next place", lambda: setattr(mc.Block, "_text_set", next_set),
            lambda: setattr(mc.Block, "_text_set", REAL["_text_set"]))
    fmt = next(iter(s["formats"]))
    dropped = dict(s, formats=dict(s["formats"], **{fmt: s["formats"][fmt][:-1]}))
    planted("a server option dropped", lambda: None, lambda: None, s=dropped)
    other = dict(s, router=dict(s["router"], policy="round_robin"))
    planted("the router's policy changed", lambda: None, lambda: None, s=other)
    if margin is not None:
        real_long_level = mc.Block.long_level

        def swapped(self, m, traffic="texts"):
            loads = mc.margin_loads(self.s, self.state)
            swap = {loads["L"]: loads["Lp"], loads["Lp"]: loads["L"]}
            return real_long_level(self, swap.get(m, m) if traffic == "texts" and self.role == "margin" else m,
                                   traffic)
        planted("the margin's two loads swapped", lambda: setattr(mc.Block, "long_level", swapped),
                lambda: setattr(mc.Block, "long_level", real_long_level))
    if expected["blocks"] and expected["blocks"][0]["kind"] == "search":
        planted("a verdict of the search flipped", lambda: setattr(harness, "flip", (0, 1)),
                lambda: setattr(harness, "flip", None))

    # the recorded verdicts against the published per-request results, with the holding rule applied here
    def recorded():
        return [verdicts_from_results(path, exp, s_["slo_ms"]) for path, (exp, s_) in zip(paths, machines)]
    for i, (n, bad) in enumerate(recorded(), start=1):
        checks.append(("container %d: the holding rule gives the recorded verdict on the published results of each "
                       "long level (%d levels)" % (i, n), n > 0 and not bad, bad[:4] or "no result file"))
    real_max_over = search.mlperf_max_over
    search.mlperf_max_over = lambda n: real_max_over(n) + 1
    try:
        differ = [x for _, bad in recorded() for x in bad]
    finally:
        search.mlperf_max_over = real_max_over
    checks.append(("planted defect seen: the holding rule allowing one more request over a limit", bool(differ),
                   differ[:2]))

    if dump:
        with open(dump, "w") as f:
            json.dump(seen, f, indent=1, sort_keys=True)
    failed = [c for c in checks if not c[1]]
    for c in checks:
        print(("ok    " if c[1] else "FAIL  ") + c[0] + ("" if c[1] else "  %s" % (c[2:],)))
    print("%d checks, %d failed" % (len(checks), len(failed)))
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
