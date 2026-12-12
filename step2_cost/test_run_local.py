"""step2_cost: the whole run() of modal_cost.py, tried on the PC without Modal and
without a GPU. Real: run(), Block.run, Block.level, Block.long_level, Block.measure, Block._client, Block._gpus_empty,
Block._start_gpu_clocks, Block.save, _commit, run_block_twice, door_open, the plugin's proof check, search.py. Fake: the volume (a folder; reload and commit do nothing), the servers
(Block.start waits a simulated start time and starts the GPU sampler with a fake Popen that writes its file; Block.stop
kills nothing: the real one sends os.killpg to process groups), the client (writes a result that holds when m is at
least the case's limit, and the plugin's proof line from the set it is given, as the plugin would), nvidia-smi, the
clock, the inputs' check, the router's version. Small text sets (16 of 5,500 lines) stand for the real ones.
The cases:
| case | what happens | what must come out |
|---|---|---|
| machine 1 | the limit at m = 4: the search finds L 4 and H 3.36; L and Lp hold in the five margin blocks | margin loads L 4, H 3.36, Lp 4.76, Lpp 5.66; blocks 0 to 5 done; the five exit blocks skipped, door closed; level k of each start takes set k (the warm-up set 1), through the plugin's variable, its proof line read |
| the door opens | in margin block 3, the run at Lp fails | the five exit blocks run at Lpp, one run each; door_open written |
| machine 2 | machine 1's settings with machine 1's margin loads, five margin blocks and five exit blocks | the five margin blocks, the last ending with the gap at L: random (no set, "no set" line), texts (set 5), texts (set 6), random; exit blocks skipped |
| machine 1 opened the door | machine 2's settings carry it | machine 2 plays its five exit runs |
| machine 2 fails at Lp | its margin run at 4.76 fails | the door opens on machine 2 |
| no limit | the setup never holds | the search ends not_held; margin and exit blocks skipped |
| texts exhausted | the setup always holds: the search would go to m = 0.5 (more than 5,500 lines) | block 0 cut, the machine stopped, every later block skipped |
| no proof line | once, a search level's client writes no proof line | the level counts in error, block 0 runs again, done |
| margin late once | the run at L is late once | run again at once, the next set; the block done |
| margin late twice | the run at Lp is late twice | the block runs again (blocks_retried), done |
| the router refused | the container has vllm-router 0.1.16 with power_of_two | no block; the error in state.json |
| started again by Modal | the same run_id runs a second time | no block; a second container entry, "stopped" |
| server dies | between two levels of block 0 | block 0 run again, the first attempt set aside |
| broke twice | margin block 1 fails at both attempts | in blocks_failed; every later block of the setup skipped |
| two in a row (two setups) | blocks 0 and 1 of two setups break twice | the machine stops: every later block skipped |
| out of time | at block 3, too little time is left | block 3 cut (failed once, not run again), the others not started |
| the start threshold | after block 2, exactly 1,199 s then 1,201 s are left | block 3 cut, then started |
Planted defects, each run on the case it must break (its check holds before, fails with the defect): the door never
opens; the gap's random levels sent with texts; the texts never exhausted; any proof line accepted.
Usage (with the modal client installed, nothing is sent to Modal):
  python3 -I -B test_run_local.py <new trace.jsonl> <machine 1's run_summary.json> <empty work dir>     (exit code 0 if every case holds)
"""
import copy
import glob
import gzip
import hashlib
import json
import os
import subprocess as real_sp
import sys
import time as real_time
import types

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import modal_cost as mc  # noqa: E402

SETUP = "nvidia-nvfp4-2x1"


class Clock:
    def __init__(self):
        self.t = 1_800_000_000.0

    def time(self):
        return self.t

    def sleep(self, x):
        self.t += x

    def strftime(self, fmt, t=None):
        return real_time.strftime(fmt, real_time.localtime(self.t if t is None else t))


class FakeProc:
    def __init__(self):
        self.dead, self.pid = False, None

    def poll(self):
        return 0 if self.dead else None


class Scenario:
    """limit(block, m) -> a level holds when it returns True; start(bench, block, attempt) may raise or move the clock;
    level(bench, block, attempt, name, m) may return {"die": True}, {"errors": n}, {"duration": s}, {"late": True} or
    {"no_proof": True}."""
    def __init__(self, holds=None, start=None, level=None, router="0.1.17"):
        self.holds, self._start, self._level, self.router = holds, start, level, router
        self.start_s, self.log = 150, []


def set_md5(path, n=None):
    with open(path, "rb") as f:
        whole = hashlib.md5(f.read()).hexdigest()
    if n is None:
        return whole
    h = hashlib.md5()
    with gzip.open(path, "rb") as f:
        for _ in range(n):
            h.update(f.readline())
    return h.hexdigest()


class Bench:
    def __init__(self, work, name):
        self.root = os.path.join(work, name)
        os.makedirs(os.path.join(self.root, "results"))
        self.clock, self.attempts, self.cur, self.sc, self.containers = Clock(), {}, {}, None, 0
        bench = self
        mc.RESULTS_DIR = os.path.join(self.root, "results")
        mc.RESULTS = types.SimpleNamespace(reload=lambda: None, commit=lambda: None)
        mc.time = self.clock
        mc.cpu_fingerprint = lambda: 0.3
        mc._raise_open_files = lambda: "patched"
        mc._check_inputs = lambda s: ({"trace_md5": "patched", "models": {}, "texts": {}}, [])
        mc.router_version = lambda: bench.sc.router

        class FakePopen:
            def __init__(self, cmd, **kw):
                if cmd[0] == "nvidia-smi":  # the GPU sampler: its file appears
                    with open(cmd[cmd.index("-f") + 1], "w") as f:
                        f.write("2026/12/01 10:00:00.000, 0, 1965, 3996, 700.0, 50, 0x0\n")
                self.pid, self.dead = None, False

            def poll(self):
                return None

        def fake_run(cmd, **kw):
            if cmd[0] == "nvidia-smi":
                if "memory.used" in cmd[1]:
                    return types.SimpleNamespace(stdout="0, 5\n1, 5\n", returncode=0)
                return types.SimpleNamespace(stdout="0, GPU-fake0, NVIDIA B200\n1, GPU-fake1, NVIDIA B200\n",
                                             returncode=0)
            return bench.client(cmd, kw)
        mc.subprocess = types.SimpleNamespace(run=fake_run, TimeoutExpired=real_sp.TimeoutExpired, Popen=FakePopen,
                                              STDOUT=real_sp.STDOUT)

        def fake_start(block):
            k = block.k
            bench.attempts[k] = bench.attempts.get(k, 0) + 1
            bench.cur.update(block=block, attempt=bench.attempts[k])
            os.makedirs(block.local, exist_ok=True)
            mc._write_json(os.path.join(block.local, "settings.json"), dict(block.s, block=block.spec))
            block._gpus_empty()
            block._start_gpu_clocks()
            health = min(block.s["server_ready_s"], max(60, block.left()))
            if bench.sc.start_s > health:
                bench.clock.t += health
                block.procs = [FakeProc()]
                raise mc.BlockFailed("servers not healthy (dead process or deadline)")
            bench.clock.t += bench.sc.start_s
            block.procs, block.ports, block.entry_port, block.homes = [FakeProc()], [8001, 8002], 8000, [None, None]
            if bench.sc._start:
                bench.sc._start(bench, block, bench.attempts[k])
            block.save()

        def fake_stop(block):  # never the real stop: it kills process groups
            for log in block.logs:
                log.close()
        mc.Block.start, mc.Block.stop = fake_start, fake_stop

    def client(self, cmd, kw):
        a = dict(zip(cmd, cmd[1:]))
        name, n, m = a["--result-filename"][:-5], int(a["--num-prompts"]), float(a["--timed-trace-sec-multiplier"])
        block, attempt = self.cur["block"], self.cur["attempt"]
        ov = (self.sc._level(self, block, attempt, name, m) if self.sc._level else None) or {}
        text_set = kw["env"].get(mc.TEXT_SET_ENV)
        self.sc.log.append((block.k, attempt, name, m, text_set))
        tr = mc.TRACE
        duration = ov.get("duration", (tr[n - 1]["timestamp"] - tr[0]["timestamp"]) * m + 5)
        if duration > kw["timeout"]:
            self.clock.t += kw["timeout"]
            raise real_sp.TimeoutExpired(cmd, kw["timeout"])
        self.clock.t += duration
        holds = self.sc.holds(block, m)
        errors = ["" for _ in range(n)]
        for i in range(ov.get("errors", 0)):
            errors[-1 - i] = "Server disconnected"
        if ov.get("die"):
            block.procs[0].dead = True
        ins, outs = [t["input_length"] for t in tr[:n]], [t["output_length"] for t in tr[:n]]
        ttft = 0.3 if holds else 0.6  # every request over 450 ms when the level fails (the holding rule counts them)
        starts = [1000.0 + (t["timestamp"] - tr[0]["timestamp"]) * m for t in tr[:n]]
        if ov.get("late"):
            starts[n // 2] += 0.15
        res = {"errors": errors, "input_lens": ins, "output_lens": outs, "start_times": starts,
               "completed": n - ov.get("errors", 0), "ttfts": [ttft] * n,
               "latencies": [ttft + 0.03 * max(0, o - 1) for o in outs], "p99_ttft_ms": ttft * 1000,
               "p99_tpot_ms": 30.0, "duration": duration, "total_output_tokens": sum(outs),
               "total_input_tokens": sum(ins), "output_throughput": sum(outs) / duration,
               "request_throughput": n / duration}
        with open(os.path.join(a["--result-dir"], name + ".json"), "w") as f:
            json.dump(res, f)
        if not ov.get("no_proof"):  # the plugin's proof line, as hybrid_trace.py writes it
            if text_set:
                kw["stdout"].write("hybrid_trace: set md5 %s, lines read %d, prompts replaced %d of %d requests, md5 "
                                   "of the prompts sent %s\n" % (set_md5(text_set), n, n, n, set_md5(text_set, n)))
            else:
                kw["stdout"].write("hybrid_trace: no set, 0 prompts replaced, %d requests\n" % n)
        return types.SimpleNamespace(returncode=0)

    def run(self, s, run_id, sc):
        self.sc, self.attempts = sc, {}
        self.containers += 1
        mc.LOCAL = os.path.join(self.root, "local_%d" % self.containers)
        try:
            ret = mc.run.local(s, run_id)
        except Exception as e:  # noqa: BLE001  (a crash of run() is a failed case, not a crashed test)
            ret = {"crash": repr(e)}
        folder = os.path.join(mc.RESULTS_DIR, "runs", run_id)
        path = os.path.join(folder, "state.json")
        st = json.load(open(path)) if os.path.exists(path) else {}
        st.setdefault("blocks_done", [])
        st.setdefault("blocks_failed", {})
        return ret, st, folder


def make_sets(folder):
    os.makedirs(folder)
    sets = []
    for k in range(16):
        path = os.path.join(folder, "set_%02d.jsonl.gz" % (k + 1))
        with open(path, "wb") as raw:
            with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as g:
                for i in range(5500):
                    g.write(b"[%d,%d]\n" % (k, i))
        sets.append({"file": os.path.basename(path), "md5": set_md5(path)})
    with open(os.path.join(folder, "meta.json"), "w") as f:
        f.write("{}")
    return {"dir": folder, "lines": 5500, "meta": {"file": "meta.json", "md5": set_md5(os.path.join(folder,
                                                                                                   "meta.json"))},
            "sets": sets}


def at(limit, override=None):
    """Holds when m >= limit, but override[(block, m)] when given."""
    return lambda blk, m: (override or {}).get((blk.k, m), m >= limit)


def levels_of(folder, k):
    path = glob.glob(os.path.join(folder, "block_%02d_*" % k, "summary.json"))
    path = [p for p in path if ".failed-" not in p]
    return json.load(open(path[0]))["steps"]["levels"] if path else []


def main():
    trace_path, settings_dir, work = sys.argv[1], sys.argv[2], sys.argv[3]
    if os.listdir(work):
        raise SystemExit("the work folder must be empty")
    short = os.path.join(work, "trace_40k.jsonl")
    with open(trace_path) as f, open(short, "w") as g:
        for i, line in enumerate(f):
            if i >= 40000:
                break
            g.write(line)
    mc.TRACE = mc._trace_times(short)
    texts = make_sets(os.path.join(work, "texts"))
    with open(settings_dir) as f:  # machine 1's run_summary.json (the copy): its settings, its blocks' names dropped
        s1 = json.load(f)["settings"]
    s1["schedule"] = [{k: v for k, v in spec.items() if k != "block"} for spec in s1["schedule"]]
    s1.update(name="step2-hybrid-machine1", timeout_s=24300, trace=short, texts=texts)  # set here
    checks, count = [], [0]

    def go(s=s1, run_id="t", **kw):
        count[0] += 1
        b = Bench(work, "case_%02d" % count[0])
        sc = Scenario(**kw)
        ret, st, folder = b.run(s, run_id, sc)
        return b, sc, ret, st, folder

    def check(name, ok, *details):
        checks.append((name, bool(ok), details))

    # machine 1
    b, sc, ret, st, folder = go(holds=at(4.0))
    check("machine 1: margin loads L 4, H 3.36, Lp 4.76, Lpp 5.66", st.get("margin_loads") == {
        "L": 4.0, "H": 3.36, "Lp": 4.76, "Lpp": 5.66}, st.get("margin_loads"), ret)
    check("machine 1: blocks 0 to 5 done, the exit blocks skipped (door closed), end", st["blocks_done"]
          == list(range(6)) and st.get("blocks_skipped") == {str(k): "the exit door is closed: no run failed at Lp"
                                                             for k in range(6, 11)}
          and st.get("door_open") is False and "end" in st, st.get("blocks_skipped"))
    ok_sets, ok_proof = True, True
    for k in range(6):
        for i, lv in enumerate(levels_of(folder, k), start=1):
            want = os.path.join(texts["dir"], "set_%02d.jsonl.gz" % i)
            ok_sets &= lv["text_set"]["place"] == i and lv["text_set"]["file"] == os.path.basename(want)
            ok_proof &= lv["plugin_proof"]["ok"] and lv["errors"] == 0
    given = [x[4] for x in sc.log]
    check("machine 1: level k of each start takes set k (the warm-up set 1)", ok_sets
          and given[0] == os.path.join(texts["dir"], "set_01.jsonl.gz"))
    check("machine 1: every level's proof line read and right", ok_proof)
    m1 = [(lv["role"], lv["sec_multiplier"], lv["holds"]) for lv in levels_of(folder, 3)]
    check("machine 1: a margin block is warm-up, L, Lp", m1 == [("warmup", 4, None), ("margin", 4.0, True),
                                                                ("margin", 4.76, True)], m1)
    check("machine 1: each block's gpu_clocks.csv on the volume", all(os.path.exists(glob.glob(os.path.join(
        folder, "block_%02d_*" % k))[0] + "/gpu_clocks.csv") for k in range(6)))
    check("machine 1: the long levels of each block in state.json", st["block_levels"]["3"] == {"margin": [
        {"name": "level_02_m4", "m": 4.0, "holds": True, "traffic": "texts"},
        {"name": "level_03_m4p76", "m": 4.76, "holds": True, "traffic": "texts"}]}, st["block_levels"].get("3"))
    firsts = [x[2] for x in sc.log if x[2].split("_")[1] == "01"]
    check("machine 1: the fingerprint in block 0 only", firsts[0] == "fingerprint_01_m4"
          and all(f == "warmup_01_m4" for f in firsts[1:]), firsts)
    s1_state = st
    with open(os.path.join(folder, "settings.json")) as f:
        s1_run = json.load(f)

    b, sc, ret, st, folder = go(holds=at(4.0, {(3, 4.76): False}))
    ex = [(x[0], x[3]) for x in sc.log if x[0] >= 6 and x[2].startswith("level")]
    check("the door opens: a run failed at Lp, the five exit blocks run at Lpp", st["blocks_done"] == list(range(11))
          and ex == [(k, 5.66) for k in range(6, 11)] and st.get("door_open") is True, ex, st.get("blocks_skipped"))

    # machine 2: machine 1's settings, with machine 1's margin loads, five margin blocks (the last ending with the
    # gap) and five exit blocks
    s2 = dict(s1_run, name="step2-hybrid-machine2", margin_loads=s1_state["margin_loads"], door_open=False,
              schedule=[{"setup": SETUP, "kind": "margin"} for _ in range(4)]
              + [{"setup": SETUP, "kind": "margin", "gap": True}] + [{"setup": SETUP, "kind": "exit"} for _ in range(5)])
    errs = mc.check_settings(s2, "m2_test")
    check("machine 2: its settings accepted", errs == [], errs)
    b, sc, ret, st, folder = go(s=s2, run_id="m2_test", holds=at(4.0))
    gap = [(lv["role"], lv["traffic"], lv["sec_multiplier"], (lv["text_set"] or {}).get("file"),
            lv["plugin_proof"]["ok"]) for lv in levels_of(folder, 4)]
    check("machine 2: the last margin block ends with the gap (random, texts, texts, random at L; sets 5 and 6)",
          gap == [("warmup", "texts", 4, "set_01.jsonl.gz", True), ("margin", "texts", 4.0, "set_02.jsonl.gz", True),
                  ("margin", "texts", 4.76, "set_03.jsonl.gz", True), ("gap", "random", 4.0, None, True),
                  ("gap", "texts", 4.0, "set_05.jsonl.gz", True), ("gap", "texts", 4.0, "set_06.jsonl.gz", True),
                  ("gap", "random", 4.0, None, True)], gap)
    rand = [x for x in sc.log if x[0] == 4 and x[2].startswith("level_0") and x[2][6:8] in ("04", "07")]
    check("machine 2: the random-token levels get no set", [x[4] for x in rand] == [None, None], rand)
    check("machine 2: the margin first, blocks 0 to 4 done, exits skipped", [(lv["role"], lv["sec_multiplier"]) for lv
                                                                            in levels_of(folder, 0)][1:]
          == [("margin", 4.0), ("margin", 4.76)] and st["blocks_done"] == list(range(5))
          and sorted(map(int, st.get("blocks_skipped", {}))) == list(range(5, 10)), st.get("blocks_skipped"))
    s2o = dict(s2, door_open=True)
    b, sc, ret, st, folder = go(s=s2o, run_id="m2o", holds=at(4.0))
    check("machine 1 opened the door: machine 2 plays its five exit runs", st["blocks_done"] == list(range(10)), st)
    b, sc, ret, st, folder = go(s=s2, run_id="m2r", holds=at(4.0, {(2, 4.76): False}))
    ex = [(x[0], x[3]) for x in sc.log if x[0] >= 5 and x[2].startswith("level")]
    check("machine 2 fails at Lp: the door opens on machine 2, the five exit runs at Lpp", st.get("door_open") is True
          and st["blocks_done"] == list(range(10)) and ex == [(k, 5.66) for k in range(5, 10)], ex,
          st.get("blocks_skipped"))

    b, sc, ret, st, folder = go(holds=at(100))
    check("no limit: margin and exit blocks skipped", st["blocks_done"] == [0]
          and set(st.get("blocks_skipped", {}).values()) == {"no margin loads: the search gave no limit"}
          and "margin_loads" not in st, st.get("blocks_skipped"))
    b, sc, ret, st, folder = go(holds=at(0.01))
    check("texts exhausted: block 0 cut, the machine stopped, every later block skipped",
          st.get("blocks_cut", {}).get("0", "").startswith("texts exhausted")
          and st.get("stopped", "").startswith("texts exhausted") and sorted(map(int, st.get("blocks_skipped", {})))
          == list(range(1, 11)) and not st["blocks_done"] and "end" in st
          and not any(x[3] < 1 for x in sc.log), st.get("blocks_cut"), st.get("stopped"))

    once = []

    def no_proof(bench, blk, a, name, m):
        if blk.k == 0 and not once and name.startswith("level_03"):
            once.append(name)
            return {"no_proof": True}
        return {}
    b, sc, ret, st, folder = go(holds=at(4.0), level=no_proof)
    check("no proof line: the level in error, block 0 run again, done", st.get("blocks_retried", {}).get("0")
          == "a level had failed requests" and 0 in st["blocks_done"] and b.attempts[0] == 2, st.get("blocks_retried"))

    def late_l(bench, blk, a, name, m):
        return {"late": True} if blk.k == 2 and name == "level_02_m4" else {}
    b, sc, ret, st, folder = go(holds=at(4.0), level=late_l)
    lv2 = [(lv["name"], lv["client_on_time"], lv["text_set"]["file"]) for lv in levels_of(folder, 2)]
    check("margin late once: run again at once with the next set, the block done", lv2 == [
        ("warmup_01_m4", True, "set_01.jsonl.gz"), ("level_02_m4", False, "set_02.jsonl.gz"),
        ("level_03_m4", True, "set_03.jsonl.gz"), ("level_04_m4p76", True, "set_04.jsonl.gz")]
          and 2 in st["blocks_done"] and "2" not in st.get("blocks_retried", {}), lv2)

    def late_lp(bench, blk, a, name, m):
        return {"late": True} if blk.k == 2 and a == 1 and m == 4.76 else {}
    b, sc, ret, st, folder = go(holds=at(4.0), level=late_lp)
    check("margin late twice: the block runs again, done", st.get("blocks_retried", {}).get("2", "").startswith(
        "the client was late twice") and 2 in st["blocks_done"], st.get("blocks_retried"))

    b, sc, ret, st, folder = go(holds=at(4.0), router="0.1.16")
    check("the router refused: no block, the error in state.json", not sc.log and not st["blocks_done"]
          and "0.1.17" in st["containers"][0].get("error", ""), st["containers"][0].get("error"))

    b, sc, ret, st, folder = go(holds=at(4.0))
    ret2, st2, _ = b.run(s1, "t", Scenario(holds=at(4.0)))
    check("started again by Modal: no block, written", ret2.get("error") == "started again by Modal: stopped"
          and not b.sc.log and len(st2["containers"]) == 2, ret2)

    b, sc, ret, st, folder = go(holds=at(4.0), level=lambda bench, blk, a, name, m: {"die": True}
                                if blk.k == 0 and a == 1 and name.startswith("level_03") else {})
    aside = glob.glob(os.path.join(folder, "block_00_%s.failed-*" % SETUP))
    check("server dead between levels: run again, first attempt set aside", len(aside) == 1
          and st.get("blocks_retried", {}) == {"0": "a server or the router died"} and 0 in st["blocks_done"], aside)

    def broken(ks):
        def start(bench, blk, a):
            if blk.k in ks:
                raise mc.BlockFailed("start checks failed: copy 0: too few right answers to the five questions")
        return start
    b, sc, ret, st, folder = go(holds=at(4.0), start=broken((1,)))
    check("broke twice: failed, every later block of the setup skipped", b.attempts.get(1) == 2
          and list(st["blocks_failed"]) == ["1"] and set(st.get("blocks_skipped", {}).values())
          == {"its setup broke twice on this machine"} and sorted(map(int, st["blocks_skipped"])) ==
          list(range(2, 11)), st)
    two = copy.deepcopy(s1)
    two["setups"]["other"] = dict(two["setups"][SETUP])
    two["schedule"] = [{"setup": SETUP, "kind": "search"}, {"setup": "other", "kind": "search"},
                       {"setup": SETUP, "kind": "margin"}, {"setup": "other", "kind": "margin"}]
    b, sc, ret, st, folder = go(s=two, holds=at(4.0), start=broken((0, 1)))
    check("two in a row broke twice (two setups): the machine stops", sorted(st["blocks_failed"]) == ["0", "1"]
          and set(st.get("blocks_skipped", {}).values()) == {"two blocks in a row broke twice: the machine stops"},
          st)

    def late(bench, blk, a):
        if blk.k == 3 and a == 1:
            bench.clock.t = blk.deadline - 300 - 100
    b, sc, ret, st, folder = go(holds=at(4.0), start=late)
    check("out of time: block 3 cut, the next not started", st["blocks_done"] == [0, 1, 2]
          and st.get("blocks_cut", {}).get("3") == "failed once, no time left to run it again: not enough container "
                                                    "time left for the next client run"
          and all(st["blocks_cut"].get(str(k)) == "not enough container time left to start this block"
                  for k in (4, 5)) and not st["blocks_failed"], st.get("blocks_cut"))
    for target, started in ((s1["server_ready_s"] - 1, False), (s1["server_ready_s"] + 1, True)):
        def end2(bench, blk, a, name, m, target=target):
            if blk.k == 2 and name.startswith("level_03"):  # block 2's last level, then 2 s of sleep
                bench.clock.t = blk.deadline - 300 - (target + 2) - 10
                return {"duration": 10}
            return {}
        b, sc, ret, st, folder = go(holds=at(4.0), level=end2)
        check("the start threshold: %d s left, block 3 %s" % (target, "started" if started else "cut"),
              (3 in b.attempts) == started and ((st.get("blocks_cut", {}).get("3")
                                                 == "not enough container time left to start this block") != started),
              st.get("blocks_cut"))
    # planted defects: each is run on the case it must break, whose check must then fail
    def door_case():
        b, sc, ret, st, folder = go(holds=at(4.0, {(3, 4.76): False}))
        return st["blocks_done"] == list(range(11))

    def gap_case():
        b, sc, ret, st, folder = go(s=s2, run_id="m2_planted", holds=at(4.0))
        return [lv["traffic"] for lv in levels_of(folder, 4)][3:] == ["random", "texts", "texts", "random"]

    def exhausted_case():
        b, sc, ret, st, folder = go(holds=at(0.01))
        return st.get("stopped", "").startswith("texts exhausted")

    def proof_case():
        done = []

        def no_proof_once(bench, blk, a, name, m):
            if blk.k == 0 and not done and name.startswith("level_03"):
                done.append(name)
                return {"no_proof": True}
            return {}
        b, sc, ret, st, folder = go(holds=at(4.0), level=no_proof_once)
        return b.attempts.get(0) == 2
    real = {"door_open": mc.door_open, "plugin_proof": mc.plugin_proof}
    real_long, real_text_set = mc.Block.long_level, mc.Block._text_set
    planted = []
    for label, case, patch, unpatch in (
            ("the door never opens", door_case, lambda: setattr(mc, "door_open", lambda s, st: False),
             lambda: setattr(mc, "door_open", real["door_open"])),
            ("the gap's random levels sent with texts", gap_case,
             lambda: setattr(mc.Block, "long_level", lambda self, m, traffic="texts": real_long(self, m, "texts")),
             lambda: setattr(mc.Block, "long_level", real_long)),
            ("the texts never exhausted", exhausted_case,
             lambda: setattr(mc.Block, "_text_set", lambda self, place, n: real_text_set(self, min(place, 16), min(
                 n, 5500))), lambda: setattr(mc.Block, "_text_set", real_text_set)),
            ("any proof line accepted", proof_case, lambda: setattr(mc, "plugin_proof", lambda t, ts, n: {
                "ok": True, "lines": []}), lambda: setattr(mc, "plugin_proof", real["plugin_proof"]))):
        holds_before = case()
        patch()
        try:
            holds_after = case()
        finally:
            unpatch()
        planted.append(("planted defect seen: " + label, holds_before and not holds_after, holds_before, holds_after))
    checks += planted
    for c in checks:
        print("%-100s %s %s" % (c[0], "ok" if c[1] else "FAILED", " ".join(str(x)[:300] for x in c[2:])
                                if not c[1] else ""))
    print("%d checks, %d failed" % (len(checks), sum(not c[1] for c in checks)))
    sys.exit(0 if all(c[1] for c in checks) else 1)


if __name__ == "__main__":
    main()
