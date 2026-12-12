"""step4_remedies: modal_remedies.py (run4, Step4Mixin, the search4 and inquiry kinds, the refusals) and
launch_remedies.py (check_step4_settings, launch), tried on the PC without Modal and without a GPU.
Real: run4, Step4Block / Step4TailBlock (start, level, _text_set, _reset_prefix_cache, _counted, long_level, run,
stop), search4_walk, margin_pair, refusal, door_open4, step 2's Block.level, Block.measure, Block._client,
run_block_twice, search._level, step 3's TailBlock (start, _client, level, stop), freeze4.signs (the real module when it is
there, else a stand-in with the same rule, said in the output), check_step4_settings, launch. Fake: as step 2's
test_run_local.py (its Bench, reused: the volume, the servers' start and stop, the client, nvidia-smi, the clock, the
inputs' check), plus the client's itls (0.03 s between tokens, or a silence when a case asks), the prefix cache's reset
(each POST recorded, answered success), the machine-state recorder's process, the GPUs' uuids, Modal's calls and volume
for the launcher.
The cases:
| case | what happens | what must come out |
|---|---|---|
| walk and pair | the pure functions on every grid case | the search's rule and the pair's |
| one notch better | holds from 6.70: search 7.92, 6.70, 5.66 | pair (6.70, 7.92), door 9.42; margins done, exits skipped (door closed); inquiry 7.92 and 9.42 with the plugin |
| as step 2 | holds from 9.42: search 7.92 fails, 9.42 holds | pair (7.92, 9.42), step 2's; the margin levels at places 2 and 3, sets 2 and 3 |
| beaten | holds from 11.2 | the machine stops after its search: margins and exits skipped with that reason; the inquiry still runs |
| late once | the run at L of margin block 2 is late | run again with the set of its place (2), after one reset of each copy's prefix cache; the next level keeps set 3 |
| freeze once | a silence of 500 ms and a send 20 ms late in the run at Lp of margin block 3 | that level not judged ("freeze"), run again with set 3 after a reset; the block done |
| freeze twice | the same, twice | the block fails ("not judged twice ... freeze") and runs again once |
| engine stop only | a silence of 500 ms, nothing else touched | judged as it is (ENGINE_ONLY_STOP written), no replay |
| refused: slow | cpu_fingerprint_s 0.24 | refusal.json, no state.json, no block |
| refused: same GPUs | the settings refuse the GPUs the container has | refusal.json, no block |
| dev mode | the servers' start | VLLM_SERVER_DEV_MODE=1 during the start only |
| start checks | a setup's expected_args_extra | merged into step 2's expected arguments for its checks only |
| settings | step 4's settings as make_step4_settings.py writes them | check_step4_settings passes them; refuses margin_loads with search4, an inquiry without the plugin, --speculative-config outside an MTP setup |
| launcher | refused, refused, accepted | three calls, run names n, n+1, n+2, pauses 15 s, the accepted name returned, no cancel |
| launcher: same GPUs | a refusal for the same GPUs | a pause of 180 s |
| launcher: ten refusals | always refused | ten calls, None, the last line says so |
| launcher: neither file | the call runs, nothing appears | None after the look, no cancel |
| separation | the separation's machine, holds from 9.42 | each copy its role's kv-transfer-config and NIXL port; the router in its separated mode; the kv_transfer_config entry cut out of the options line before step 2's checks and its roles checked; the guard ok at each level |
| separation: silent fallback once | the copy that writes computes the prompts itself in one level | that level not judged ("guard"), run again with its set after a reset |
| separation: a wrong role | the copy that writes says kv_producer | the start checks fail, the block runs again |
| separation's short trial | its second small block and the accuracy test | four blocks: a long level at 7.92; a restart and 120 s at 7.92; an accuracy block on the separation (through its separated router) and one on step 2's setup; each accuracy block writes the trial request, lm-eval's result at its top level and each copy's /metrics |
| the guards | the settings, the freeze file, the launcher's stops | the second machine at the grid's pair; a short trial's level run again with its set, its cache emptied once more at the block's end; step 4's md5 next to the module; a block more, a key more in a block, a block on another setup, an option or an environment variable more: refused; prepare() on a fabricated freeze file; main without --detach; a call that fails with state.json on the volume; a folder already there; the guard at 4,045 and 4,046 tokens for 4,005 requests; a reset refused twice then accepted, and refused five times; a log that cannot be written: nothing called |
| the English guard | a French name slipped into a frozen file, and frozen with it | prepare() refuses it (check_english.py); the file put back, it passes |
| the routing | the router's rule kv_aware on the chunks' setup: the pure functions; its short trial as written, and with its level late once; its machine as written, holds from 2.83; holds nothing at 4.76; a level run again; the router's version 0.1.16 | the walk from 4.76 and the pair with the floor at 4.76; step 2's router command with --log-level debug under kv_aware only, read by step 2's Block.start; kv_aware accepted under 0.1.17 only; the choice lines counted on a real line; the short trial: after the warm-up, one level at 4.76 with the set of place 2 and its own choice lines, run again with its set when it is late, the cache emptied at the block's end; search 4.76 to 2.38, pair (2.83, 3.36), door 4.00, five margin blocks; each judged level records its own choice lines (router_kv) and none under power_of_two; below 4.76 the machine stops after its search; under 0.1.16 no block |
| the size block | step4-size as written (the first launch) | one inquiry block done: warm-up, 7.92 (set 2), 9.42 (set 3); step 3's two plugins for the servers, nothing for the client; step 4's md5 in state.json |
Planted defects, each run on the case it must break: the client of a block without the plugin loads step 3's plugin;
a replay that takes the next set; no reset before a replay; the freeze rule ignored; the pair (9.42, 11.2) for L 9.42
(L and its next lighter load); a slow processor accepted; the routing's search started at 7.92; its floor left at
9.42; the choice lines counted from the log's start; kv_aware refused; step 2's router command put back.
Usage (with the modal client installed, nothing is sent to Modal):
  PYTHONDONTWRITEBYTECODE=1 <python with modal> -I -B test_modal_remedies.py <trace.jsonl> <step3-base.json> <empty work dir>
"""
import glob
import json
import os
import sys
import types

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "step2_cost"))
sys.path.insert(0, HERE)
STUB = not os.path.exists(os.path.join(HERE, "freeze4.py"))
if STUB:  # the freeze rule, only until freeze4.py is there; the output says it
    freeze_stub = types.ModuleType("freeze4")

    def _signs(level, trace_times, m, tokens_per_chunk_max=1):
        itls = level["itls"]
        c = max((max(x) if x else 0.0) for x in itls) * 1000
        sil = sum(1 for x in itls for g in x if g >= 0.3)
        e = sum(1 for o, x in zip(level["output_lens"], itls) if o - tokens_per_chunk_max * (len(x) + 1) >= 8)
        st = level["start_times"]
        f = max(((st[i] - st[0]) - (trace_times[i] - trace_times[0]) * m) * 1000 for i in range(len(st)))
        verdict = ("FREEZE" if (e >= 1 or f >= 15) else "ENGINE_ONLY_STOP") if c >= 300 else None
        return {"C_ms": c, "silences_300": sil, "E": e, "F_ms": f, "verdict": verdict}
    freeze_stub.signs = _signs
    sys.modules["freeze4"] = freeze_stub

import test_run_local as trl  # noqa: E402  (step 2's fakes)
import modal_remedies as mr  # noqa: E402
import launch_remedies as lr  # noqa: E402
import make_step4_settings as mss  # noqa: E402

mc = trl.mc
REAL_BLOCK_START = mc.Block.start  # step 2's own start, before any fake bench replaces it
RESETS, POPENS = [], []
# one choice line of vllm-router 0.1.17 under kv_aware at the log level debug, as it wrote it (colour codes included),
# and the other line it writes for the same request, which is not a choice line
KV_LINE = ('\x1b[2m2026-12-08 16:25:48\x1b[0m \x1b[34mDEBUG\x1b[0m \x1b[2mvllm_router_rs::policies::kv_aware\x1b[0m'
           '\x1b[2m:\x1b[0m \x1b[2msrc/policies/kv_aware.rs\x1b[0m\x1b[2m:\x1b[0m\x1b[2m1314:\x1b[0m KV prefix decision '
           '\x1b[3moutcome\x1b[0m\x1b[2m=\x1b[0m"unverified_identity" \x1b[3mworker\x1b[0m\x1b[2m=\x1b[0m'
           '"http://127.0.0.1:8001" \x1b[3minput_tokens\x1b[0m\x1b[2m=\x1b[0m576 \x1b[3mnew_prefill_tokens\x1b[0m'
           '\x1b[2m=\x1b[0m576 \x1b[3mcredited_prefix_tokens\x1b[0m\x1b[2m=\x1b[0m0 \x1b[3mused_binding\x1b[0m'
           '\x1b[2m=\x1b[0mfalse')
KV_OTHER = ('2026-12-08 16:25:48 DEBUG vllm_router_rs::routers::http::router: src/routers/http/router.rs:1675: KV '
            'request selected attempt=0 worker_url="http://127.0.0.1:8001" target=http://127.0.0.1:8001 rank=0 '
            'new_prefill_tokens=576 input_known=false')
KV_START = ('2026-12-08 16:25:48  WARN vllm_router_rs::kv_index::discovery: src/kv_index/discovery.rs:338: kv_index '
            'http://127.0.0.1:8001: no block_size from /get_server_info - cannot index')
KV_EXTRA = 4  # the requests the real client sends beside a level's (step 2's selections: the level's requests + 4)


def kv_line(port, tokens, outcome="unverified_identity", new=None):
    """KV_LINE for another copy, other tokens, another outcome."""
    line = KV_LINE.replace("127.0.0.1:8001", "127.0.0.1:%d" % port).replace('"unverified_identity"', '"%s"' % outcome)
    line = line.replace("input_tokens\x1b[0m\x1b[2m=\x1b[0m576", "input_tokens\x1b[0m\x1b[2m=\x1b[0m%d" % tokens)
    return line.replace("new_prefill_tokens\x1b[0m\x1b[2m=\x1b[0m576",
                        "new_prefill_tokens\x1b[0m\x1b[2m=\x1b[0m%d" % (tokens if new is None else new))


class FakeResp:
    def __init__(self, body):
        self.body = body

    def read(self):
        return self.body

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def fake_urlopen(req, timeout=None):
    url = req.full_url if hasattr(req, "full_url") else str(req)
    RESETS.append(url)
    return FakeResp(b'{"success": true}')


class FakeRecorder:
    def __init__(self, cmd, **kw):
        POPENS.append(cmd)
        self.pid = 2 ** 22 + 12345  # no such process: the stop's killpg fails and is caught

    def wait(self, timeout=None):
        return 0


mr.urllib.request.urlopen = fake_urlopen
PD = {"router": [], "serve": [], "roles": {}, "checks_local": []}
REAL_START_PD = mr.Step4Mixin._start_pd
mr.subprocess = types.SimpleNamespace(Popen=FakeRecorder, STDOUT=-2, run=mr.subprocess.run)


class Bench4(trl.Bench):
    """step 2's fake bench, with the client's itls and the cases' silences; run() calls run4."""

    def __init__(self, work, name, fp=0.16, uuids=("GPU-fake0", "GPU-fake1")):
        super().__init__(work, name)
        fake_popen = mc.subprocess.Popen

        class PDPopen:
            """The separation's servers and router: each server writes its options line as vLLM prints it, with
            the KVTransferConfig object of its role (or a wrong role when a case asks); the router's command is kept."""
            def __init__(self, cmd, **kw):
                if cmd[:2] == ["vllm", "serve"]:
                    PD["serve"].append((cmd, {k: v for k, v in kw.get("env", {}).items()
                                              if k.startswith(("VLLM_NIXL", "VLLM_SSM", "VLLM_KV", "VLLM_PORT",
                                                               "VLLM_SERVER_DEV", "VLLM_PLUGINS", "CUDA_VISIBLE"))}))
                    cfg = json.loads(cmd[cmd.index("--kv-transfer-config") + 1]) if "--kv-transfer-config" in cmd \
                        else None
                    role = PD["roles"].get(cmd[cmd.index("--port") + 1], cfg and cfg["kv_role"])
                    entry = (", 'kv_transfer_config': KVTransferConfig(kv_connector='%s', engine_id='e1', "
                             "kv_role='%s', kv_connector_extra_config={'ucx_backend_params': "
                             "{'ucx_error_handling_mode': 'none'}})" % (cfg["kv_connector"], role)) if cfg else ""
                    kw["stdout"].write("INFO 12-07 10:00:00 [utils.py:1] non-default args: {'model_tag': 'x', "
                                       "'port': %s%s}\n" % (cmd[cmd.index("--port") + 1], entry))
                    kw["stdout"].flush()
                    self.pid, self.dead = None, False
                elif cmd[0] == "vllm-router":
                    PD["router"].append(cmd)
                    self.pid, self.dead = None, False
                else:
                    fp_ = fake_popen(cmd, **kw)
                    self.pid, self.dead = fp_.pid, False

            def poll(self):
                return None
        mc.subprocess.Popen = PDPopen
        mr.bench._wait_healthy = lambda port, deadline, proc=None: True
        mr.HOMES_ROOT = os.path.join(self.root, "homes")
        mr.bench._sampler = lambda ports, path, stop: None
        mc.Block._start_checks = lambda blk: PD["checks_local"].append(blk.local)

        def start_pd(block):  # as step 2's fake start: the bench knows the block and its attempt
            k = block.k
            bench.attempts[k] = bench.attempts.get(k, 0) + 1
            bench.cur.update(block=block, attempt=bench.attempts[k])
            bench.dev_mode_seen.append(os.environ.get(mr.DEV_MODE_ENV))
            return REAL_START_PD(block)
        mr.Step4Mixin._start_pd = start_pd
        mc.cpu_fingerprint = lambda: fp
        mr.gpu_uuids = lambda: sorted(uuids)
        mr.RESULTS = mc.RESULTS
        self.dev_mode_seen, self.prefixed, self.plugins_seen, self.client_plugins_seen = [], [], [], []
        self.kv_written = []
        bench = self
        real_fake_start = mc.Block.start

        def start(block):
            bench.dev_mode_seen.append(os.environ.get(mr.DEV_MODE_ENV))
            bench.plugins_seen.append((block.setup.get("tail"), os.environ.get("VLLM_PLUGINS")))
            real_fake_start(block)
            if block.s["router"]["policy"] == mr.KV_POLICY:  # the router's log as it starts under kv_aware
                with open(os.path.join(block.local, "router.log"), "a") as f:
                    f.write(KV_START + "\n" + kv_line(8001, 11) + "\n")  # a choice before any level: a start's
        mc.Block.start = start

    def client(self, cmd, kw):
        a = dict(zip(cmd, cmd[1:]))
        name, m = a["--result-filename"][:-5], float(a["--timed-trace-sec-multiplier"])
        block, attempt = self.cur["block"], self.cur["attempt"]
        self.prefixed.append((block.k, "--request-id-prefix" in cmd))
        self.client_plugins_seen.append((block.setup.get("tail"), (kw.get("env") or {}).get("VLLM_PLUGINS")))
        ov = (self.sc._level(self, block, attempt, name, m) if self.sc._level else None) or {}
        scenario_level = self.sc._level
        t_before = self.clock.t
        self.sc._level = lambda *a: {k: v for k, v in ov.items() if k not in ("silence", "send_late_ms", "fallback")}
        try:  # the case's answer, asked once, is given to step 2's fake client too
            r = super().client(cmd, kw)
        finally:
            self.sc._level = scenario_level
        path = os.path.join(a["--result-dir"], name + ".json")
        with open(path) as f:
            res = json.load(f)
        res["itls"] = [[0.03] * max(0, o - 1) for o in res["output_lens"]]
        if ov.get("silence"):
            res["itls"][3] = [0.5] + res["itls"][3][1:] if res["itls"][3] else [0.5]
        if ov.get("send_late_ms"):
            res["start_times"][7] += ov["send_late_ms"] / 1000.0
        with open(path, "w") as f:
            json.dump(res, f)
        if block.s["router"]["policy"] == mr.KV_POLICY:  # the router's lines of this client run: two per request
            n = len(res["output_lens"]) + KV_EXTRA
            with open(os.path.join(block.local, "router.log"), "a") as f:
                for i in range(n):
                    f.write(kv_line(8001 + i % 2, 100 + i % 7) + "\n" + KV_OTHER + "\n")
            self.kv_written.append((block.k, name, n))
        if block.setup.get("pd"):  # the sampler's rows of the copy that writes, around the level
            n = len(res["output_lens"])
            rows = []
            rows.append({"t": t_before - 0.5, "port": 8002, "lines": self._pd_lines()})
            self.pd_counts["done"] += n
            self.pd_counts["local"] += n * (1000 if ov.get("fallback") else 1)
            rows.append({"t": self.clock.t + 0.5, "port": 8002, "lines": self._pd_lines()})
            with open(os.path.join(block.local, "metrics_samples.jsonl"), "a") as f:
                for row in rows:
                    f.write(json.dumps(row) + "\n")
        return r

    def _pd_lines(self):
        return ['vllm:prompt_tokens_by_source_total{engine="0",source="local_compute"} %s' % self.pd_counts["local"],
                'vllm:request_success_total{engine="0",finished_reason="length"} %s' % self.pd_counts["done"]]

    def run(self, s, run_id, sc):
        self.sc, self.attempts = sc, {}
        self.pd_counts = {"local": 0.0, "done": 0.0}
        self.containers += 1
        mc.LOCAL = os.path.join(self.root, "local_%d" % self.containers)
        RESETS.clear()
        try:
            ret = mr.run4(s, run_id)
        except Exception as e:  # noqa: BLE001
            import traceback
            ret = {"crash": repr(e), "tb": traceback.format_exc()[-1500:]}
        folder = os.path.join(mc.RESULTS_DIR, "runs", run_id)
        path = os.path.join(folder, "state.json")
        st = json.load(open(path)) if os.path.exists(path) else {}
        st.setdefault("blocks_done", [])
        return ret, st, folder


def main():
    trace_path, s3_path, work = sys.argv[1], sys.argv[2], sys.argv[3]
    if os.listdir(work):
        raise SystemExit("the work folder must be empty")
    short = os.path.join(work, "trace_40k.jsonl")
    with open(trace_path) as f, open(short, "w") as g:
        for i, line in enumerate(f):
            if i >= 40000:
                break
            g.write(line)
    mc.TRACE = mc._trace_times(short)
    texts = trl.make_sets(os.path.join(work, "texts"))
    sdir = os.path.join(work, "settings")
    os.makedirs(sdir)
    mss.main(["x", s3_path, sdir, "--chunk-size", "2048"])
    settings = {}
    for name in ("step4-size", "step4-trial-chunks", "step4-chunks", "step4-trial-mtp", "step4-mtp"):
        with open(os.path.join(sdir, name + ".json")) as f:
            settings[name] = json.load(f)
    routing_settings = {}
    for name in ("step4-trial-routing", "step4-routing"):
        with open(os.path.join(sdir, name + ".json")) as f:
            routing_settings[name] = json.load(f)
    checks, count = [], [0]

    def check(name, ok, *details):
        checks.append((name, bool(ok), details))

    def machine(**kw):
        s = json.loads(json.dumps(settings["step4-chunks"]))
        s.update(trace=short, texts=texts, **kw)
        return s

    def go(s, fp=0.16, uuids=("GPU-fake0", "GPU-fake1"), **kw):
        count[0] += 1
        b = Bench4(work, "case_%02d" % count[0], fp=fp, uuids=uuids)
        sc = trl.Scenario(**kw)
        ret, st, folder = b.run(s, "t", sc)
        return b, sc, ret, st, folder

    def levels(folder, k):
        return trl.levels_of(folder, k)

    # walk and pair -----------------------------------------------------------------------------------------------
    w = mr.search4_walk(lambda m: m >= 6.70)
    check("walk: holds from 6.70: 7.92 H, 6.70 H, 5.66 F; L 6.70, H 5.66", w == {
        "levels": [(7.92, True), (6.70, True), (5.66, False)], "L": 6.70, "H": 5.66, "status": "ok"}, w)
    w = mr.search4_walk(lambda m: m >= 9.42)
    check("walk: holds from 9.42: 7.92 F, 9.42 H; L 9.42, H 7.92", w["levels"] == [(7.92, False), (9.42, True)]
          and w["L"] == 9.42 and w["H"] == 7.92, w)
    w = mr.search4_walk(lambda m: False)
    check("walk: nothing holds: 7.92, 9.42, 11.2, 13.3, status below", w["levels"] == [
        (7.92, False), (9.42, False), (11.2, False), (13.3, False)] and w["L"] is None and w["status"] == "below", w)
    w = mr.search4_walk(lambda m: True)
    check("walk: everything holds: six levels, status at_least, L 3.36", [x[0] for x in w["levels"]] == [
        7.92, 6.70, 5.66, 4.76, 4.00, 3.36] and w["L"] == 3.36 and w["status"] == "at_least", w)
    pairs = {L: mr.margin_pair(L) for L in (None, 13.3, 11.2, 9.42, 7.92, 6.70, 5.66, 3.36)}
    check("pair: step 2's pair, the stop, the grid's next lighter loads", pairs == {
        None: None, 13.3: None, 11.2: None, 9.42: {"L": 7.92, "Lp": 9.42, "Lpp": 11.2},
        7.92: {"L": 7.92, "Lp": 9.42, "Lpp": 11.2}, 6.70: {"L": 6.70, "Lp": 7.92, "Lpp": 9.42},
        5.66: {"L": 5.66, "Lp": 6.70, "Lpp": 7.92}, 3.36: {"L": 3.36, "Lp": 4.00, "Lpp": 4.76}}, pairs)
    check("refusal: fast accepted, 0.20 and 0.24 refused, same GPUs refused",
          mr.refusal({}, 0.16, ["a"]) is None and mr.refusal({}, 0.20, ["a"]) and mr.refusal({}, 0.24, ["a"])
          and mr.refusal({"step4": {"refuse_gpus": ["b", "a"]}}, 0.16, ["a", "b"])
          and mr.refusal({"step4": {"refuse_gpus": ["b", "c"]}}, 0.16, ["a", "b"])
          and mr.refusal({"step4": {"refuse_gpus": ["c", "d"]}}, 0.16, ["a", "b"]) is None)

    # one notch better --------------------------------------------------------------------------------------------
    b, sc, ret, st, folder = go(machine(), holds=trl.at(6.70))
    s4 = (st.get("step4") or {}).get("search4") or {}
    check("one notch better: pair (6.70, 7.92), door 9.42", st.get("margin_loads") == {
        "L": 6.70, "Lp": 7.92, "Lpp": 9.42, "H": 5.66} and s4.get("L_r") == 6.70, st.get("margin_loads"), ret)
    check("one notch better: blocks 0 to 5 and the inquiry (11) done, exits skipped (door closed)",
          st["blocks_done"] == [0, 1, 2, 3, 4, 5, 11] and all(
              st.get("blocks_skipped", {}).get(str(k)) == "the exit door is closed: no run failed at Lp"
              for k in range(6, 11)), st["blocks_done"], st.get("blocks_skipped"), ret)
    inq = [(lv["role"], lv["sec_multiplier"], lv["text_set"]["place"]) for lv in levels(folder, 11)]
    check("one notch better: the inquiry block is warm-up, 7.92 (set 2), 9.42 (set 3), role inquiry", inq == [
        ("warmup", 4, 1), ("inquiry", 7.92, 2), ("inquiry", 9.42, 3)], inq)
    check("one notch better: the plugin's request-id prefix in the inquiry block only (step 2's client elsewhere)",
          {k for k, p in b.prefixed if p} == {11} and all(not p for k, p in b.prefixed if k != 11), b.prefixed[:20])
    check("one notch better: no prefix-cache reset (no replay)", RESETS == [], RESETS)
    check("one notch better: the servers start with VLLM_SERVER_DEV_MODE=1, the client without",
          set(b.dev_mode_seen) == {"1"} and os.environ.get(mr.DEV_MODE_ENV) is None, b.dev_mode_seen)
    check("one notch better: the servers of a block without the plugin load step 2's two plugins only; with "
          "the plugin, step 3's", all(v == mr.STEP2_PLUGINS for t, v in b.plugins_seen if t != "on")
          and all(v == "serve_ladder_steps,serve_ladder_finished" for t, v in b.plugins_seen if t == "on")
          and any(t == "on" for t, v in b.plugins_seen) and os.environ.get("VLLM_PLUGINS") is None, b.plugins_seen[:3])
    check("one notch better: the client of a block without the plugin is given step 2's two plugins; with the plugin, "
          "nothing, as step 3's", all(v == mr.STEP2_PLUGINS for t, v in b.client_plugins_seen
                                                            if t != "on")
          and all(v is None for t, v in b.client_plugins_seen if t == "on")
          and any(t == "on" for t, v in b.client_plugins_seen) and any(t != "on" for t, v in b.client_plugins_seen),
          b.client_plugins_seen[:3])
    check("one notch better: the recorder started for each block", len(POPENS) >= 7
          and all(c[1] == mr.RECORDER for c in POPENS), len(POPENS))
    check("one notch better: under power_of_two no level records the choices of kv_aware",
          all("router_kv" not in lv for k in (0, 1, 11) for lv in levels(folder, k)) and b.kv_written == [])

    # as step 2 ---------------------------------------------------------------------------------------------------
    b, sc, ret, st, folder = go(machine(), holds=trl.at(9.42))
    check("as step 2: pair (7.92, 9.42)", st.get("margin_loads", {}).get("L") == 7.92
          and st["margin_loads"]["Lp"] == 9.42, st.get("margin_loads"))
    m2 = [(lv["role"], lv["sec_multiplier"], lv["text_set"]["place"], lv["holds"]) for lv in levels(folder, 2)]
    check("as step 2: a margin block is warm-up, 7.92 at place 2 (fails), 9.42 at place 3 (holds)", m2 == [
        ("warmup", 4, 1, None), ("margin", 7.92, 2, False), ("margin", 9.42, 3, True)], m2)

    # beaten -------------------------------------------------------------------------------------------------------
    b, sc, ret, st, folder = go(machine(), holds=trl.at(11.2))
    why = (st.get("step4") or {}).get("stop_after_search", "")
    check("beaten: the machine stops after its search; margins and exits skipped with that reason",
          why.startswith("no load held") and all(st.get("blocks_skipped", {}).get(str(k)) == why for k in range(1, 11))
          and st["blocks_done"] == [0, 11], st.get("blocks_skipped"), st["blocks_done"])

    # late once -----------------------------------------------------------------------------------------------------
    def late_once():
        done = []

        def f(bench, blk, attempt, name, m):
            if blk.k == 2 and m == 7.92 and not done:
                done.append(1)
                return {"late": True}
            return {}
        return f
    b, sc, ret, st, folder = go(machine(), holds=trl.at(6.70), level=late_once())
    lv2 = [(lv["name"], lv["text_set"]["place"], lv.get("replay"), lv["holds"]) for lv in levels(folder, 2)]
    check("late once: the run at Lp (7.92, place 3) run again with set 3, not set 4", lv2 == [
        ("warmup_01_m4", 1, None, None), ("level_02_m6p7", 2, False, True), ("level_03_m7p92", 3, False, None),
        ("level_04_m7p92", 3, True, True)], lv2)
    check("late once: one reset of each copy's prefix cache before the replay",
          [u for u in RESETS if u.endswith("/reset_prefix_cache")] == [
              "http://127.0.0.1:8001/reset_prefix_cache", "http://127.0.0.1:8002/reset_prefix_cache"], RESETS)

    # freeze once and twice; engine stop only ---------------------------------------------------------------------
    def freeze(times):
        state = {"n": 0}

        def f(bench, blk, attempt, name, m):
            if blk.k == 3 and m == 7.92 and name.startswith("level") and state["n"] < times:
                state["n"] += 1
                return {"silence": True, "send_late_ms": 20}
            return {}
        return f
    b, sc, ret, st, folder = go(machine(), holds=trl.at(6.70), level=freeze(1))
    lv3 = levels(folder, 3)
    frozen = [lv for lv in lv3 if (lv.get("freeze") or {}).get("verdict") == "FREEZE"]
    check("freeze once: one level not judged (freeze), run again with its set after a reset; block 3 done",
          len(frozen) == 1 and frozen[0].get("not_judged") == "freeze" and 3 in st["blocks_done"]
          and len(RESETS) == 2 and lv3[-1]["text_set"]["place"] == 3 and lv3[-1].get("replay") is True,
          [(lv["name"], lv["text_set"]["place"], (lv.get("freeze") or {}).get("verdict")) for lv in lv3], RESETS)
    b, sc, ret, st, folder = go(machine(), holds=trl.at(6.70), level=freeze(2))
    check("freeze twice: block 3 fails (not judged twice, freeze) and runs again once",
          "3" in st.get("blocks_retried", {}) and "freeze" in st["blocks_retried"]["3"] and 3 in st["blocks_done"],
          st.get("blocks_retried"))

    def engine_only(bench, blk, attempt, name, m):
        if blk.k == 3 and m == 7.92 and name.startswith("level"):
            return {"silence": True}
        return {}
    b, sc, ret, st, folder = go(machine(), holds=trl.at(6.70), level=engine_only)
    lv3 = levels(folder, 3)
    check("engine stop only: judged as it is, ENGINE_ONLY_STOP written, no replay",
          [(lv.get("freeze") or {}).get("verdict") for lv in lv3[1:]] == [None, "ENGINE_ONLY_STOP"]
          and len(lv3) == 3 and RESETS == [], [(lv["name"], lv.get("freeze")) for lv in lv3])

    # refusals ----------------------------------------------------------------------------------------------------
    b, sc, ret, st, folder = go(machine(), fp=0.24, holds=trl.at(6.70))
    check("refused: slow: refusal.json, no state.json, no block", ret.get("refused", "").startswith("processor not fast")
          and os.path.exists(os.path.join(folder, mr.REFUSAL)) and not os.path.exists(os.path.join(folder, "state.json")),
          ret)
    b, sc, ret, st, folder = go(machine(step4={"refuse_gpus": ["GPU-fake1", "GPU-fake0"]}), holds=trl.at(6.70))
    check("refused: same GPUs: refusal.json, no block", "same GPUs" in str(ret.get("refused"))
          and not os.path.exists(os.path.join(folder, "state.json")), ret)

    # start checks: expected_args_extra -----------------------------------------------------------------------------
    seen = {}
    real_checks = mc.Block._start_checks
    mc.Block._start_checks = lambda self: seen.update(self.s["start_checks"]["expected_non_default_args"])
    try:
        s = machine()
        blk = mr.make_block(s, 0, s["schedule"][0], "/nowhere", {"run_id": "t"}, True, 1e12)
        blk._start_checks()
        after = dict(blk.s["start_checks"]["expected_non_default_args"])
    finally:
        mc.Block._start_checks = real_checks
    check("start checks: max_num_scheduled_tokens 2048 added for the checks only",
          seen.get("max_num_scheduled_tokens") == 2048 and "max_num_scheduled_tokens" not in after, seen)

    # settings ----------------------------------------------------------------------------------------------------
    errs = {name: lr.check_step4_settings(dict(settings[name]), name.replace("-", "_") + "_20261207_1")
            for name in settings}
    check("settings: check_step4_settings passes step 4's five files", all(not e for e in errs.values()), errs)
    bad = json.loads(json.dumps(settings["step4-chunks"]))
    bad["margin_loads"] = {"L": 7.92, "Lp": 9.42, "Lpp": 11.2, "H": 5.66}
    bad2 = json.loads(json.dumps(settings["step4-chunks"]))
    bad2["setups"][bad2["schedule"][-1]["setup"]]["tail"] = "off"
    bad3 = json.loads(json.dumps(settings["step4-chunks"]))
    fmt = bad3["models"][bad3["setups"][bad3["schedule"][0]["setup"]]["model"]]["format"]
    bad3["formats"][fmt] = bad3["formats"][fmt] + ["--speculative-config", mss.MTP_CONFIG]
    check("settings: margin_loads with search4, an inquiry without the plugin, --speculative-config outside the MTP "
          "are refused", all(lr.check_step4_settings(x, "step4_chunks_20261207_1") for x in (bad, bad2, bad3)),
          [lr.check_step4_settings(x, "step4_chunks_20261207_1")[:1] for x in (bad, bad2, bad3)])

    # launcher ------------------------------------------------------------------------------------------------------
    class Call:
        def __init__(self, plan, cancels):
            self.plan, self.cancels, self.object_id = plan, cancels, "fc-fake"

        def get(self, timeout=None):
            kind = self.plan.pop(0) if self.plan else "running"
            if kind == "running":
                raise TimeoutError()
            if kind == "refused":
                return {"refused": "processor not fast: 0.24", "cpu_fingerprint_s": 0.24}
            if kind == "same":
                return {"refused": "the same GPUs as the first machine: a, b"}
            return {"run_id": "x"}

        def cancel(self):
            self.cancels.append(1)

    class Fn:
        def __init__(self, plans):
            self.plans, self.calls, self.cancels = plans, [], []

        def spawn(self, s, run_id):
            self.calls.append(run_id)
            return Call(self.plans.pop(0), self.cancels)

    class Vol:
        """The run folders appear once their run was called (a folder there before the call stops the
        launcher); `before` lists those that exist before any call."""
        def __init__(self, seen, fn=None, before=()):
            self.seen, self.fn, self.before = seen, fn, set(before)

        def listdir(self, path):
            run = path.split("/")[-1]
            if run not in self.before and (self.fn is None or run not in self.fn.calls):
                return []
            return [types.SimpleNamespace(path=path + "/" + n) for n in self.seen.get(run, [])]

    def launch(plans, seen, before=()):
        fn, sleeps = Fn(plans), []
        clock = [0.0]

        def sleep(x):
            sleeps.append(x)
            clock[0] += x
        out = lr.launch({"gpu": "B200:2"}, "step4_chunks_20261207_1", os.path.join(work, "launch_%d.jsonl" % len(
            plans)), fn=fn, volume=Vol(seen, fn, before), sleep=sleep, now=lambda: clock[0])
        return out, fn, sleeps
    out, fn, sleeps = launch([["refused"], ["refused"], ["running"]], {"step4_chunks_20261207_3": ["state.json"]})
    check("launcher: refused, refused, accepted: names n, n+1, n+2, pauses 15 s, accepted, no cancel",
          out == "step4_chunks_20261207_3" and fn.calls == ["step4_chunks_20261207_1", "step4_chunks_20261207_2",
                                                              "step4_chunks_20261207_3"]
          and sleeps[:2] == [15, 15] and not fn.cancels, out, fn.calls, sleeps)
    out, fn, sleeps = launch([["same"], ["running"]], {"step4_chunks_20261207_2": ["state.json"]})
    check("launcher: a refusal for the same GPUs is followed by a pause of 180 s", sleeps[0] == 180, sleeps)
    out, fn, sleeps = launch([["refused"] for _ in range(10)], {})
    check("launcher: ten refusals: ten calls, None", out is None and len(fn.calls) == 10, fn.calls)
    out, fn, sleeps = launch([["running"]], {})
    check("launcher: neither file within the look: None, no cancel", out is None and not fn.cancels
          and sum(sleeps) >= lr.LOOK_S, sum(sleeps))

    # separation ----------------------------------------------------------------------------------------------------
    sep = {}
    for name in ("step4-separation", "step4-trial-separation"):
        with open(os.path.join(sdir, name + ".json")) as f:
            sep[name] = json.load(f)

    def sep_machine():
        s = json.loads(json.dumps(sep["step4-separation"]))
        s.update(trace=short, texts=texts)
        return s
    PD["serve"].clear()
    PD["router"].clear()
    PD["checks_local"].clear()
    b, sc, ret, st, folder = go(sep_machine(), holds=trl.at(9.42))
    serve0 = [x for x in PD["serve"] if x[0][x[0].index("--port") + 1] == "8001"]
    serve1 = [x for x in PD["serve"] if x[0][x[0].index("--port") + 1] == "8002"]
    ok_roles = (serve0 and serve1 and '"kv_role":"kv_producer"' in serve0[0][0][-1]
                and '"kv_role":"kv_consumer"' in serve1[0][0][-1]
                and serve0[0][1].get("VLLM_NIXL_SIDE_CHANNEL_PORT") == "5559"
                and serve1[0][1].get("VLLM_NIXL_SIDE_CHANNEL_PORT") == "6000"
                and serve0[0][1].get("CUDA_VISIBLE_DEVICES") == "0" and serve1[0][1].get("CUDA_VISIBLE_DEVICES") == "1"
                and all(x[1].get("VLLM_SERVER_DEV_MODE") == "1" for x in PD["serve"]))
    check("separation: each copy its role's kv-transfer-config, its NIXL port and its GPU; dev mode on", ok_roles,
          [(x[0][-1][:40], x[1]) for x in PD["serve"][:2]])
    check("separation: its servers load step 2's two plugins only", PD["serve"] and all(
        x[1].get("VLLM_PLUGINS") == mr.STEP2_PLUGINS for x in PD["serve"]), [x[1] for x in PD["serve"][:2]])
    fmt_sep = sep["step4-separation"]["formats"]["nvfp4-step1"]
    check("separation: each server's command is vllm serve, the model, its name and its port, then the format's "
          "options (step 2's), then its role's kv-transfer-config, and nothing more",
          bool(PD["serve"]) and all(x[0][:2] == ["vllm", "serve"] and x[0][3:6:2] == ["--served-model-name", "--port"]
                                    and x[0][7:] == fmt_sep + ["--kv-transfer-config", kv]
                                    for xs, kv in ((serve0, mss.KV_P), (serve1, mss.KV_D)) for x in xs),
          [x[0][7:] for x in PD["serve"][:2]])
    check("separation: the router in its separated mode (prefill 8001, decode 8002)", PD["router"] and all(
        "--vllm-pd-disaggregation" in c and c[c.index("--prefill") + 1] == "http://127.0.0.1:8001"
        and c[c.index("--decode") + 1] == "http://127.0.0.1:8002" and "--worker-urls" not in c for c in PD["router"]),
        PD["router"][:1])
    read = [os.path.basename(x) for x in PD["checks_local"]]
    check("separation: step 2's checks read the logs with kv_transfer_config cut out", read and set(read) == {
        "options_read"}, read[:3])
    cut = open(os.path.join(PD["checks_local"][0], "server_0.log")).read()
    check("separation: the cut line is a Python literal without the entry", "kv_transfer_config" not in cut
          and mc.core.server_start_lines(cut)["non_default_args"] == {"model_tag": "x", "port": 8001}, cut[:200])
    g = [lv.get("guard") for k in range(6) for lv in levels(folder, k) if lv["role"] != "warmup"]
    check("separation: the machine as step 2 (pair 7.92, 9.42), the guard ok at every level",
          st.get("margin_loads", {}).get("L") == 7.92 and g and all(x and x["ok"] for x in g)
          and st["blocks_done"] == [0, 1, 2, 3, 4, 5], st["blocks_done"], g[:2], ret)

    def fallback_once():
        done = []

        def f(bench, blk, attempt, name, m):
            if blk.k == 2 and m == 9.42 and not done:
                done.append(1)
                return {"fallback": True}
            return {}
        return f
    b, sc, ret, st, folder = go(sep_machine(), holds=trl.at(9.42), level=fallback_once())
    lv2 = levels(folder, 2)
    check("separation: a silent fallback once: that level not judged (guard), run again with its set after a reset",
          [(lv.get("not_judged"), lv["text_set"]["place"]) for lv in lv2[1:]] == [(None, 2), ("guard", 3), (None, 3)]
          and len(RESETS) == 2 and 2 in st["blocks_done"],
          [(lv["name"], lv.get("not_judged"), lv["text_set"]["place"], (lv.get("guard") or {}).get("ok"))
           for lv in lv2], RESETS)
    PD["roles"]["8002"] = "kv_producer"
    try:
        b, sc, ret, st, folder = go(sep_machine(), holds=trl.at(9.42))
    finally:
        PD["roles"].clear()
    check("separation: a wrong role on the copy that writes: the start checks fail, the block runs again",
          "0" in st.get("blocks_retried", {}) and "kv_role is not kv_consumer" in st["blocks_retried"]["0"],
          st.get("blocks_retried"), ret)
    tr = sep["step4-trial-separation"]["schedule"]
    check("separation's short trial (its second small block and accuracy): long 7.92, a restart and 120 s, accuracy on the separation "
          "and on step 2's setup", tr == [
              {"setup": "nvidia-nvfp4-1p1d", "kind": "fixed", "levels": [{"m": 7.92, "requests": 4005}]},
              {"setup": "nvidia-nvfp4-1p1d", "kind": "fixed", "levels": [[7.92, 120]]},
              {"setup": "nvidia-nvfp4-1p1d", "kind": "accuracy"}, {"setup": "nvidia-nvfp4-2x1", "kind": "accuracy"}],
          tr)
    calls = []

    def fake_lm_eval(base, block_dir, budget, tokenizer):
        calls.append(base)
        with open(os.path.join(block_dir, mr.accuracy4.RESULTS_FILE), "w") as f:
            json.dump({"results": {"gsm8k": {"exact_match,strict-match": 0.9}},
                       "n-samples": {"gsm8k": {"effective": 200}}}, f)
        with open(os.path.join(block_dir, "lm_eval.log"), "w") as f:
            f.write("done\n")
        return {"rc": 0, "strict": 0.9}
    real_j = (mr.accuracy4.copy_gsm8k, mr.accuracy4.simple_prompt, mr.accuracy4.lm_eval, mr.accuracy4.metrics)
    mr.accuracy4.copy_gsm8k = lambda: ["datasets--openai--gsm8k"]
    mr.accuracy4.simple_prompt = lambda base: {"ok": True}
    mr.accuracy4.lm_eval = fake_lm_eval
    mr.accuracy4.metrics = lambda port: "vllm:nixl_xfer_time_seconds_count %d" % (200 if port == 8002 else 0)
    try:
        s = json.loads(json.dumps(sep["step4-trial-separation"]))
        s.update(trace=short, texts=texts)
        PD["router"].clear()
        b, sc, ret, st, folder = go(s, holds=trl.at(9.42))
    finally:
        (mr.accuracy4.copy_gsm8k, mr.accuracy4.simple_prompt, mr.accuracy4.lm_eval, mr.accuracy4.metrics) = real_j
    import glob as _g
    jdirs = sorted(p for p in _g.glob(os.path.join(folder, "block_0[23]_*")) if ".failed" not in p)
    files = [sorted(os.listdir(p)) for p in jdirs]
    check("separation's short trial: the four blocks done; the accuracy blocks through the separated router, then "
          "step 2's", st["blocks_done"] == [0, 1, 2, 3] and calls == ["http://127.0.0.1:8000/v1"] * 2
          and len(PD["router"]) == 3, st["blocks_done"], calls, len(PD["router"]), ret)
    check("separation's short trial: each accuracy block keeps lm-eval's result, its log and each copy's /metrics",
          all(mr.accuracy4.RESULTS_FILE in f and "lm_eval.log" in f and "metrics_8001.txt" in f
              and "metrics_8002.txt" in f for f in files) and len(files) == 2, files)
    check("separation's short trial: each accuracy block keeps each copy's /metrics of before the trial request",
          len(files) == 2 and all("metrics_8001_before.txt" in f and "metrics_8002_before.txt" in f for f in files),
          files)

    # the guards: the settings, the freeze file, the launcher's stops ---------------------------------------------------
    step2_fmt = json.load(open(lr.STEP2_SETTINGS))["settings"]["formats"][lr.STEP2_FORMAT]
    errs = {name: lr.check_step4_settings(dict(settings[name]), name.replace("-", "_") + "_20261207_1", step2=step2_fmt)
            for name in settings}
    check("each format is step 2's plus its remedy's options only (step 2's settings as machine 1 ran)",
          all(not e for e in errs.values()), errs)
    extra = json.loads(json.dumps(settings["step4-mtp"]))
    extra["schedule"].append(dict(extra["schedule"][1]))
    opt = json.loads(json.dumps(settings["step4-mtp"]))
    fmt = list(opt["formats"])[0]
    opt["formats"][fmt] = opt["formats"][fmt] + ["--block-size", "128"]
    check("a block too many, an option too many: refused",
          lr.check_step4_settings(extra, "step4_mtp_20261207_1", step2=step2_fmt)
          and lr.check_step4_settings(opt, "step4_mtp_20261207_1", step2=step2_fmt))
    errs = {name: lr.check_step4_settings(sep[name], name.replace("-", "_") + "_20261207_1", step2=step2_fmt)
            for name in sep}
    check("the separation's settings pass too (its machine and its short trial)", all(not e for e in errs.values()),
          errs)

    def tampered(name, change):
        t = json.loads(json.dumps(dict(settings, **sep)[name]))
        change(t)
        return lr.check_step4_settings(t, name.replace("-", "_") + "_20261207_1", step2=step2_fmt)

    def sep_copy(t):
        return t["setups"]["nvidia-nvfp4-1p1d"]["pd"]["copies"][1]
    runs = [{"backend": "openai", "endpoint": "/v1/completions", "input_len": 1000, "output_len": 100,
             "num_prompts": 50, "max_concurrency": 8, "timeout_s": 600}]
    bad = {"a margin block with random runs": tampered("step4-mtp", lambda t: t["schedule"][3].update(runs=runs)),
           "a margin block with a gap": tampered("step4-mtp", lambda t: t["schedule"][3].update(gap=True)),
           "an option more on a copy of the separation": tampered(
               "step4-separation", lambda t: sep_copy(t)["args"].append("--enforce-eager")),
           "an environment variable more on a copy of the separation": tampered(
               "step4-separation", lambda t: sep_copy(t)["env"].update(VLLM_SOMETHING="1")),
           "the separation's trial: its two accuracy blocks on the same setup (no reference)": tampered(
               "step4-trial-separation", lambda t: t["schedule"][3].update(setup=t["schedule"][2]["setup"])),
           "the separation's trial: its long level on step 2's setup (the remedy not tried)": tampered(
               "step4-trial-separation", lambda t: t["schedule"][0].update(setup=t["schedule"][3]["setup"])),
           "the chunks' machine: a margin block on the setup with the plugin": tampered(
               "step4-chunks", lambda t: t["schedule"][3].update(setup=t["schedule"][11]["setup"]))}
    wanted = {"a margin block with random runs": "keys beyond", "a margin block with a gap": "keys beyond",
              "an option more on a copy of the separation": "are not the separation's",
              "an environment variable more on a copy of the separation": "are not the separation's",
              "the separation's trial: its two accuracy blocks on the same setup (no reference)": "blocks' setups",
              "the separation's trial: its long level on step 2's setup (the remedy not tried)": "blocks' setups",
              "the chunks' machine: a margin block on the setup with the plugin": "blocks' setups"}
    for label, found in bad.items():
        check("refused, for its own reason: %s" % label, any(wanted[label] in e for e in found), found[:2])
    # prepare() on a fabricated freeze file, in a copy of the frozen files
    import shutil
    root = os.path.join(work, "freeze")
    proj = os.path.join(root, lr.tail.PROJECT)
    for n in lr.FROZEN:
        os.makedirs(os.path.dirname(os.path.join(proj, n)), exist_ok=True)
        shutil.copyfile(os.path.join(HERE, "..", n), os.path.join(proj, n))
    os.makedirs(os.path.join(proj, "settings"))
    spath = os.path.join(proj, "settings", "step4-mtp.json")
    shutil.copyfile(os.path.join(sdir, "step4-mtp.json"), spath)
    names = [lr.tail.PROJECT + "/" + n for n in lr.FROZEN] + [lr.tail.PROJECT + "/settings/step4-mtp.json"]

    def freeze_file(name, rows):
        path = os.path.join(work, name)
        with open(path, "w") as f:
            f.write("# a fabricated freeze file\n\n| file | md5 |\n|---|---|\n")
            for n in rows:
                f.write("| %s | %s |\n" % (n, mr._md5(os.path.join(root, n))))
        return path

    def prepared(freeze, run_id="step4_mtp_20261207_1"):
        try:
            return "passes: %d blocks" % len(lr.prepare(spath, run_id, freeze, root=root)["schedule"])
        except SystemExit as e:
            return str(e)
    full = freeze_file("freeze_full.md", names)
    got = [prepared(full), prepared(full, "step4_chunks_20261207_1"), prepared(full, "step4_mtp_20261207_0"),
           prepared(freeze_file("freeze_no_freeze4.md", [n for n in names if not n.endswith("/freeze4.py")])),
           prepared(freeze_file("freeze_no_settings.md", names[:-1]))]
    real_md5 = lr.STEP2_SETTINGS_MD5
    lr.STEP2_SETTINGS_MD5 = "0" * 32
    try:
        got.append(prepared(full))
    finally:
        lr.STEP2_SETTINGS_MD5 = real_md5
    for changed in ("machine_state.py", "make_step4_settings.py"):
        target = os.path.join(proj, "step4_remedies", changed)
        if not os.path.exists(target):  # not among the frozen files copied above: nothing guards it
            got.append("%s is not among the frozen files" % changed)
            continue
        with open(target, "rb") as f:
            saved = f.read()
        with open(target, "a") as f:
            f.write("\n# changed after the freeze\n")
        got.append(prepared(full))
        with open(target, "wb") as f:
            f.write(saved)
    got.append(prepared(full))
    # the English guard: a French name slipped into a frozen file, then frozen with it (written backwards here, so
    # that this file itself passes the guard)
    target = os.path.join(proj, "step4_remedies", "machine_state.py")
    with open(target, "rb") as f:
        saved = f.read()
    with open(target, "a") as f:
        f.write("\n%s = 1\n" % "tate"[::-1])
    slipped = prepared(freeze_file("freeze_slipped.md", names))
    with open(target, "wb") as f:
        f.write(saved)
    check("planted defect seen: a French name slipped into a frozen file, and frozen with it: prepare() refuses it "
          "by the English guard; the file put back, it passes",
          "French words" in slipped and "machine_state.py" in slipped and "name: %s" % "tate"[::-1] in slipped
          and prepared(full) == "passes: 11 blocks", slipped)
    check("prepare() passes a full freeze file and the right name; it refuses another settings' name, the "
          "number 0, a frozen file absent from the table, the settings absent from the table, a file of the "
          "container changed after the freeze; the files put back, it passes again",
          got[0] == "passes: 11 blocks" and "the run's name must be step4_mtp_" in got[1]
          and "the run's name must be step4_mtp_" in got[2] and "freeze4.py (not in the freeze file)" in got[3]
          and "settings/step4-mtp.json (not in the freeze file)" in got[4]
          and "machine_state.py (another md5)" in got[6]
          and got[8] == "passes: 11 blocks" and lr.tail.FROZEN is not lr.FROZEN, got[:5], got[6], got[8])
    check("prepare() refuses step 2's settings of another md5 than the one the launcher holds",
          "step 2's settings" in got[5], got[5])
    check("prepare() refuses make_step4_settings.py changed after the freeze (the launcher imports it)",
          "make_step4_settings.py (another md5)" in got[7], got[7])
    # the size block, the first launch of step 4's code: its settings as written, through the container's loop
    sz = json.loads(json.dumps(settings["step4-size"]))
    sz.update(trace=short, texts=texts)
    b, sc, ret, st, folder = go(sz, holds=trl.at(6.70))
    lv0 = [(lv["role"], lv["sec_multiplier"], lv["text_set"]["place"]) for lv in levels(folder, 0)]
    check("the size block (step4-size as written): one inquiry block done: warm-up, 7.92 (set 2), 9.42 (set 3); "
          "step 3's two plugins for the servers, nothing for the client; step 4's md5 in state.json",
          st["blocks_done"] == [0] and lv0 == [("warmup", 4, 1), ("inquiry", 7.92, 2), ("inquiry", 9.42, 3)]
          and set(b.plugins_seen) == {("on", "serve_ladder_steps,serve_ladder_finished")}
          and set(b.client_plugins_seen) == {("on", None)} and all(p for k, p in b.prefixed)
          and all((st.get("containers") or [{}])[0].get("step4_md5", {"x": None}).values())
          and not st.get("margin_loads") and bool(st.get("end")), st["blocks_done"], lv0, sorted(set(b.plugins_seen)),
          sorted(set(b.client_plugins_seen), key=str), ret)
    s1 = machine()
    for L, ok in ((6.70, True), (7.92, True)):
        st1 = {"run_id": "step4_chunks_20261207_1", "margin_loads": dict(mr.margin_pair(L), H=5.66),
               "containers": [{"gpus": ["0, GPU-a, NVIDIA B200", "1, GPU-b, NVIDIA B200"]}]}
        s2 = mss.second_machine(s1, st1)
        e2 = lr.check_step4_settings(s2, "step4_chunks_m2_20261208_1", step2=step2_fmt)
        check("the winner's second machine at the pair of L %s passes the checks" % L, not e2 and s2["step4"][
            "refuse_gpus"] == ["GPU-a", "GPU-b"], e2)
    bad2 = mss.second_machine(s1, {"run_id": "x", "margin_loads": {"L": 6.70, "Lp": 7.97, "Lpp": 9.48, "H": 5.66},
                                   "containers": [{"gpus": ["0, GPU-a, x"]}]})
    check("a second machine whose pair is not the grid's is refused", lr.check_step4_settings(
        bad2, "step4_chunks_m2_20261208_1", step2=step2_fmt))

    def late_trial(times):
        state = {"n": 0}

        def f(bench, blk, attempt, name, m):
            if name.startswith("level") and state["n"] < times:
                state["n"] += 1
                return {"late": True}
            return {}
        return f
    tr = json.loads(json.dumps(settings["step4-trial-chunks"]))
    tr.update(trace=short, texts=texts)
    b, sc, ret, st, folder = go(tr, holds=trl.at(6.70), level=late_trial(1))
    lv0 = levels(folder, 0)
    check("a short trial's level late once is run again with its set (2), after one reset of each copy's cache",
          [(lv["text_set"]["place"], lv.get("replay")) for lv in lv0[1:]] == [(2, False), (2, True)]
          and len(RESETS) == 4 and st["blocks_done"] == [0], [(lv["name"], lv["text_set"]["place"]) for lv in lv0],
          RESETS)
    summ = json.load(open([q for q in glob.glob(os.path.join(folder, "block_00_*", "summary.json"))
                           if ".failed-" not in q][0]))
    whys = [r.get("why") for r in summ["step4"]["prefix_cache_resets"]]
    check("a short trial's block empties each copy's cache once more after its last level, and writes "
          "that the answer was success", whys == ["before a level run again", "the end of a short trial's block"]
          and summ["step4"].get("end_of_trial_reset_ok") is True, whys, summ["step4"].get("end_of_trial_reset_ok"))
    b, sc, ret, st, folder = go(tr, holds=trl.at(6.70), level=late_trial(2))
    check("a short trial's level not judged twice: the block fails and runs again", "0" in st.get(
        "blocks_retried", {}) and "not judged twice" in st["blocks_retried"]["0"], st.get("blocks_retried"))
    real_urlopen = mr.urllib.request.urlopen
    mr.urllib.request.urlopen = lambda req, timeout=None: FakeResp(b'{"success": false}')
    try:
        b, sc, ret, st, folder = go(machine(), holds=trl.at(6.70), level=late_once())
    finally:
        mr.urllib.request.urlopen = real_urlopen
    check("a reset answered success false five times: the block fails", "2" in st.get("blocks_retried", {})
          and "prefix cache" in st["blocks_retried"]["2"], st.get("blocks_retried"))
    blk = types.SimpleNamespace(ports=[8001, 8002], local=os.path.join(work, "guard"))
    os.makedirs(blk.local, exist_ok=True)
    rows = [{"t": 0.5, "port": 8002, "lines": ['vllm:prompt_tokens_by_source_total{source="local_compute"} 0',
                                                'vllm:request_success_total{finished_reason="length"} 0']}]
    for name, local in (("at 4,045 tokens for 4,005 requests", 4045), ("at 4,046 tokens for 4,005 requests", 4046)):
        with open(os.path.join(blk.local, "metrics_samples.jsonl"), "w") as f:
            for r in rows + [{"t": 9.5, "port": 8002, "lines": [
                    'vllm:prompt_tokens_by_source_total{source="local_compute"} %d' % local,
                    'vllm:request_success_total{finished_reason="length"} 4005']}]:
                f.write(json.dumps(r) + "\n")
        g = mr.Step4Mixin._pd_guard(blk, {"t0": 1.0, "t1": 9.0, "router_lines": []})
        check("the guard %s: %s" % (name, "ok" if local == 4045 else "violated"), g["ok"] is (local == 4045), g)

    class Tiny(mr.Step4Mixin):
        """Just what _reset_prefix_cache reads of a block: one copy's port and the summary."""
        def __init__(self):
            self.ports, self.summary = [8001], {}

    def reset_with(answers):
        posts, slept, tiny = [], [], Tiny()

        def urlopen(req, timeout=None):
            posts.append(req.full_url)
            return FakeResp(answers[min(len(posts), len(answers)) - 1])
        real = mr.urllib.request.urlopen, mc.time
        mr.urllib.request.urlopen, mc.time = urlopen, types.SimpleNamespace(time=lambda: 0.0, sleep=slept.append)
        try:
            tiny._reset_prefix_cache()
            out = "emptied"
        except mc.BlockFailed as e:
            out = str(e)
        finally:
            mr.urllib.request.urlopen, mc.time = real
        return out, len(posts), slept, tiny.summary["step4"]["prefix_cache_resets"][0]["copies"][0]["success"]
    no, yes = b'{"success": false}', b'{"success": true}'
    got = reset_with([no, no, yes])
    check("a reset refused twice then answered success: emptied at the third try, after two waits of 5 s",
          got == ("emptied", 3, [5, 5], True), got)
    got = reset_with([no])
    check("a reset always refused: five tries, no more, then the block fails",
          got[0].startswith("the prefix cache could not be emptied") and got[1:] == (5, [5] * 5, False), got)
    flat = os.path.join(work, "flat")
    os.makedirs(flat)
    for name in mr.STEP4_FILES:
        with open(os.path.join(HERE, "..", name), "rb") as f, open(os.path.join(flat, os.path.basename(name)), "wb") as g:
            g.write(f.read())
    real_here = mr.HERE
    mr.HERE = flat
    try:
        md5s = mr.step4_md5()
    finally:
        mr.HERE = real_here
    check("step 4's md5 read next to the module when the sources are flat (the container's /root)",
          all(md5s.values()), md5s)
    check("the launcher refuses to run without --detach", lr.detached(["modal", "run", "--detach", "x"])
          and lr.detached(["modal", "run", "-d", "x"]) and not lr.detached(["modal", "run", "x"]))
    raw_main = getattr(getattr(lr.main, "info", None), "raw_f", None)
    real_argv = sys.argv
    sys.argv = ["modal", "run", "launch_remedies.py::main", "--settings", "x"]
    try:
        raw_main("no_such_settings.json", "x", os.path.join(work, "no_such_freeze.md"), os.path.join(work, "never.jsonl"))
        r10 = "main went on"
    except SystemExit as e:
        r10 = str(e)
    except Exception as e:  # noqa: BLE001
        r10 = "main went on: %r" % e
    finally:
        sys.argv = real_argv
    check("main itself, called without --detach, refuses before it reads anything",
          r10.startswith("refused: launch with `modal run --detach`"), r10)

    class FailingCall:
        object_id = "fc-fake"

        def get(self, timeout=None):
            raise ConnectionError("connection lost")

    class FnFails:
        def __init__(self):
            self.calls = []

        def spawn(self, s, run_id):
            self.calls.append(run_id)
            return FailingCall()
    fn11, log11 = FnFails(), os.path.join(work, "launch_failed_call.jsonl")
    out = lr.launch({"gpu": "B200:2"}, "step4_chunks_20261207_1", log11, fn=fn11,
                    volume=Vol({"step4_chunks_20261207_1": ["state.json"]}, fn11), sleep=lambda x: None,
                    now=lambda: 0.0)
    rec11 = [json.loads(line) for line in open(log11)]
    check("a call that fails while its container wrote state.json: None, one call, and the log's line says "
          "on_volume: state", out is None and fn11.calls == ["step4_chunks_20261207_1"] and len(rec11) == 1
          and str(rec11[0].get("verdict")).startswith("container failed") and rec11[0].get("on_volume") == "state",
          out, fn11.calls, rec11)
    out, fn, sleeps = launch([["running"]], {"step4_chunks_20261207_1": ["refusal.json"]},
                             before=["step4_chunks_20261207_1"])
    check("a run name whose folder exists already: nothing is called", out is None and fn.calls == [], fn.calls)
    fn18, clock18 = Fn([["running"]]), [0.0]

    def sleep18(x):  # a clock that goes on: without the correction the launcher's look ends, it does not loop
        clock18[0] += x
    try:
        lr.launch({"gpu": "B200:2"}, "step4_chunks_20261207_1", os.path.join(work, "no_such_dir", "log.jsonl"),
                  fn=fn18, volume=Vol({}), sleep=sleep18, now=lambda: clock18[0])
        r18 = False
    except OSError:
        r18 = True
    check("a log that cannot be written stops the launcher before any call", r18 and fn18.calls == [], r18,
          fn18.calls)

    # the routing: the router's rule kv_aware on the chunks' setup -------------------------------------------------
    w = mr.search4_walk(lambda m: m >= 2.83, 4.76)
    check("routing: the walk from 4.76, holds from 2.83: 4.76, 4.00, 3.36, 2.83 held, 2.38 failed; L 2.83, H 2.38",
          w == {"levels": [(4.76, True), (4.00, True), (3.36, True), (2.83, True), (2.38, False)], "L": 2.83,
                "H": 2.38, "status": "ok"}, w)
    w = mr.search4_walk(lambda m: True, 4.76)
    check("routing: the walk from 4.76, everything holds: six levels down to 2.00, status at_least",
          [x[0] for x in w["levels"]] == [4.76, 4.00, 3.36, 2.83, 2.38, 2.00] and w["L"] == 2.00 and w["H"] is None
          and w["status"] == "at_least", w)
    w = mr.search4_walk(lambda m: m >= 5.66, 4.76)
    check("routing: the walk from 4.76, holds from 5.66: 4.76 failed, 5.66 held; L 5.66, H 4.76",
          w == {"levels": [(4.76, False), (5.66, True)], "L": 5.66, "H": 4.76, "status": "ok"}, w)
    w = mr.search4_walk(lambda m: False, 4.76)
    check("routing: the walk from 4.76, nothing holds: six levels up to 11.2, status below",
          [x[0] for x in w["levels"]] == [4.76, 5.66, 6.70, 7.92, 9.42, 11.2] and w["L"] is None
          and w["status"] == "below", w)
    pairs = {L: mr.margin_pair(L, 4.76) for L in (None, 9.42, 5.66, 4.76, 4.00, 2.38, 2.00)}
    check("routing: the pair with the floor at 4.76: none for a lighter L; (4.76, 5.66) and the door at 6.70; "
          "(2.00, 2.38) and the door at 2.83", pairs == {
              None: None, 9.42: None, 5.66: None, 4.76: {"L": 4.76, "Lp": 5.66, "Lpp": 6.70},
              4.00: {"L": 4.00, "Lp": 4.76, "Lpp": 5.66}, 2.38: {"L": 2.38, "Lp": 2.83, "Lpp": 3.36},
              2.00: {"L": 2.00, "Lp": 2.38, "Lpp": 2.83}}, pairs)
    check("routing: the search's loads are step 2's without the settings' key, the settings' with it",
          mr.search4_loads({}) == (7.92, 9.42) and mr.search4_loads(routing_settings["step4-routing"]) == (4.76, 4.76)
          and mr.search4_loads(settings["step4-chunks"]) == (7.92, 9.42))
    urls = ["http://127.0.0.1:8001", "http://127.0.0.1:8002"]
    step2_cmd = ["vllm-router", "--host", "127.0.0.1", "--port", "8000", "--policy", "power_of_two",
                 "--disable-retries", "--worker-urls"] + urls
    kv_cmd = mr.router_command4("kv_aware", [8001, 8002])
    check("routing: the router's command is step 2's for step 2's rules; under kv_aware, the same with that rule and "
          "--log-level debug before --worker-urls",
          mr.STEP2_ROUTER_COMMAND("power_of_two", [8001, 8002]) == step2_cmd
          and mr.router_command4("power_of_two", [8001, 8002]) == step2_cmd
          and mr.router_command4("round_robin", [8001, 8002]) == mr.STEP2_ROUTER_COMMAND("round_robin", [8001, 8002])
          and kv_cmd == step2_cmd[:6] + ["kv_aware", "--disable-retries", "--log-level", "debug", "--worker-urls"] + urls
          and mr.router_command4("kv_aware", [8001, 8002], 8100)[4] == "8100", kv_cmd)

    def start_reads_step4_command():
        return ("router_command" in REAL_BLOCK_START.__code__.co_names
                and REAL_BLOCK_START.__globals__["router_command"] is mr.router_command4)
    check("routing: step 2's Block.start reads the name router_command in its module, where it is step 4's command",
          start_reads_step4_command() and mc.router_command is mr.router_command4)
    check("routing: kv_aware is accepted under vllm-router 0.1.17 only; step 2's two rules by step 2's rule",
          mr.router_refused4("kv_aware", "0.1.17") is None
          and all(mr.router_refused4("kv_aware", v) for v in ("0.1.16", "0.1.18", "0.2.0", "x", None))
          and mr.router_refused4("power_of_two", "0.1.17") is None and mr.router_refused4("round_robin", "0.1.16") is None
          and mr.router_refused4("power_of_two", "0.1.16") == mc.router_refused("power_of_two", "0.1.16") is not None
          and mr.router_refused4("other", "0.1.17") == mc.router_refused("other", "0.1.17") is not None,
          [mr.router_refused4("kv_aware", v) for v in ("0.1.17", "0.1.16", None)])
    text = "\n".join([KV_START, KV_LINE, KV_OTHER, kv_line(8002, 548), kv_line(8002, 1000, "prefix_cost", 200),
                      kv_line(8001, 0, "missing_tokens"), "KV prefix decision without its fields", ""])
    got = mr.kv_decisions(text)
    check("routing: the choice lines counted on the router's own line (colour codes included): per outcome and per "
          "copy, with the tokens; the request's other line and a line without the fields are not choices",
          got == {"decisions": 4, "outcomes": {"missing_tokens": 1, "prefix_cost": 1, "unverified_identity": 2},
                  "workers": {urls[0]: {"decisions": 2, "input_tokens": 576, "new_prefill_tokens": 576},
                              urls[1]: {"decisions": 2, "input_tokens": 1548, "new_prefill_tokens": 748}}}
          and mr.kv_decisions("") == {"decisions": 0, "outcomes": {}, "workers": {}}, got)

    def routing(**kw):
        s = json.loads(json.dumps(routing_settings["step4-routing"]))
        s.update(trace=short, texts=texts, **kw)
        return s

    def late_at(k, load):
        done = []

        def f(bench, blk, attempt, name, m):
            if blk.k == k and m == load and name.startswith("level") and not done:
                done.append(1)
                return {"late": True}
            return {}
        return f

    def kv_ok(bench, folder, k):
        """Every judged level of block k records its own choice lines, and its warm-up none."""
        written = {name: n for kk, name, n in bench.kv_written if kk == k}
        lv = levels(folder, k)
        return bool(lv) and all("router_kv" not in x for x in lv if x["role"] == "warmup") and all(
            x.get("router_kv") == {"decisions": written[x["name"]],
                                   "outcomes": {"unverified_identity": written[x["name"]]},
                                   "workers": x["router_kv"]["workers"]}
            and written[x["name"]] == x["num_prompts"] + KV_EXTRA and x.get("router_lines") == []
            and sorted(x["router_kv"]["workers"]) == urls
            and sum(w["decisions"] for w in x["router_kv"]["workers"].values()) == written[x["name"]]
            for x in lv if x["role"] != "warmup")
    errs = {name: lr.check_step4_settings(dict(s), name.replace("-", "_") + "_20261209_1")
            for name, s in routing_settings.items()}
    check("routing: check_step4_settings passes its two files", all(not e for e in errs.values()), errs)
    # the routing's short trial, as written: its one block, and its level at 4.76 run again when it is late
    tr = json.loads(json.dumps(routing_settings["step4-trial-routing"]))
    tr.update(trace=short, texts=texts)
    b, sc, ret, st, folder = go(tr, holds=trl.at(4.76))
    lvt = levels(folder, 0)
    summ = json.load(open([q for q in glob.glob(os.path.join(folder, "block_00_*", "summary.json"))
                           if ".failed-" not in q][0]))
    whys = [r.get("why") for r in summ["step4"]["prefix_cache_resets"]]
    check("routing's short trial as written: its one block is done under kv_aware; after the warm-up, one level at "
          "4.76 with the set of place 2, which records its own choice lines; the cache is emptied at the block's end",
          st["blocks_done"] == [0] and [lv["role"] for lv in lvt] == ["warmup", "fixed"]
          and lvt[1]["name"] == "level_02_m4p76" and lvt[1]["text_set"]["place"] == 2 and kv_ok(b, folder, 0)
          and summ.get("router", {}).get("policy") == "kv_aware" and whys == ["the end of a short trial's block"]
          and summ["step4"].get("end_of_trial_reset_ok") is True,
          [(lv["name"], lv["role"], lv.get("router_kv")) for lv in lvt], st["blocks_done"], whys, ret)
    b, sc, ret, st, folder = go(tr, holds=trl.at(4.76), level=late_trial(1))
    lvt = levels(folder, 0)
    check("routing's short trial, its level late once: it is run again with its set (2) after one reset of each "
          "copy's cache, and each of the two attempts records its own choice lines",
          [(lv["name"], lv["text_set"]["place"], lv.get("replay")) for lv in lvt[1:]]
          == [("level_02_m4p76", 2, False), ("level_03_m4p76", 2, True)] and len(RESETS) == 4
          and st["blocks_done"] == [0] and kv_ok(b, folder, 0),
          [(lv["name"], lv["text_set"]["place"], lv.get("router_kv")) for lv in lvt], RESETS, ret)
    b, sc, ret, st, folder = go(routing(), holds=trl.at(2.83), level=late_at(0, 4.0))
    s4 = (st.get("step4") or {}).get("search4") or {}
    lv0 = [(lv["name"], lv["text_set"]["place"], lv.get("replay"), lv["holds"]) for lv in levels(folder, 0)
           if lv["role"] != "warmup"]
    check("routing, holds from 2.83: the search runs 4.76, 4.00 (late, run again with set 3), 3.36, 2.83, 2.38",
          lv0 == [("level_02_m4p76", 2, False, True),
                  ("level_03_m4", 3, False, None), ("level_04_m4", 3, True, True), ("level_05_m3p36", 4, False, True),
                  ("level_06_m2p83", 5, False, True), ("level_07_m2p38", 6, False, False)]
          and [lv["role"] for lv in levels(folder, 0)][0] == "warmup"
          and s4.get("walk") == [[4.76, True], [4.0, True], [3.36, True], [2.83, True], [2.38, False]], lv0, s4, ret)
    check("routing, holds from 2.83: pair (2.83, 3.36), door 4.00; blocks 0 to 5 done, exits skipped (door closed)",
          st.get("margin_loads") == {"L": 2.83, "Lp": 3.36, "Lpp": 4.0, "H": 2.38} and s4.get("L_r") == 2.83
          and st["blocks_done"] == [0, 1, 2, 3, 4, 5] and all(
              st.get("blocks_skipped", {}).get(str(k)) == "the exit door is closed: no run failed at Lp"
              for k in range(6, 11)), st.get("margin_loads"), st["blocks_done"], st.get("blocks_skipped"))
    m1 = [(lv["role"], lv["sec_multiplier"], lv["text_set"]["place"], lv["holds"]) for lv in levels(folder, 1)]
    check("routing, holds from 2.83: a margin block is warm-up, 2.83 at place 2, 3.36 at place 3", m1 == [
        ("warmup", 4, 1, None), ("margin", 2.83, 2, True), ("margin", 3.36, 3, True)], m1)
    check("routing, holds from 2.83: every judged level records its own choice lines (the level's requests and the "
          "client's four others, none of the router's start, none of the level before), its warm-up none",
          all(kv_ok(b, folder, k) for k in range(6)) and len(b.kv_written) == 7 + 5 * 3,
          [(lv["name"], lv.get("router_kv")) for lv in levels(folder, 0)][:3], len(b.kv_written))
    summary0 = json.load(open(glob.glob(os.path.join(folder, "block_00_*", "summary.json"))[0]))
    check("routing, holds from 2.83: the block's summary names the rule kv_aware and the setup of the routing",
          summary0.get("router", {}).get("policy") == "kv_aware" and summary0.get("setup", "").endswith("-kv"),
          summary0.get("router"), summary0.get("setup"))

    def routing_small():
        return go(routing(), holds=trl.at(5.66))
    b, sc, ret, st, folder = routing_small()
    why = (st.get("step4") or {}).get("stop_after_search", "")
    check("routing, holds nothing at 4.76: 4.76 failed, 5.66 held; the machine stops after its search (floor 4.76)",
          why == "no load held at 4.76 or heavier (L_r 5.66): the machine stops after its search"
          and all(st.get("blocks_skipped", {}).get(str(k)) == why for k in range(1, 11)) and st["blocks_done"] == [0]
          and ((st.get("step4") or {}).get("search4") or {}).get("walk") == [[4.76, False], [5.66, True]],
          why, st.get("blocks_skipped"), st["blocks_done"])
    b, sc, ret, st, folder = go(routing(), holds=trl.at(2.83), router="0.1.16")
    check("routing, vllm-router 0.1.16: no block, the refusal in state.json",
          not st["blocks_done"] and "under vllm-router 0.1.17 only" in str(st.get("containers", [{}])[-1].get("error")),
          st.get("containers", [{}])[-1].get("error"))

    # planted defects -----------------------------------------------------------------------------------------------
    def case_routing_walk():
        b, sc, ret, st, folder = routing_small()
        return ((st.get("step4") or {}).get("search4") or {}).get("walk") == [[4.76, False], [5.66, True]]

    def case_routing_floor():
        b, sc, ret, st, folder = routing_small()
        return bool((st.get("step4") or {}).get("stop_after_search")) and st["blocks_done"] == [0]

    def case_routing_kv():
        b, sc, ret, st, folder = routing_small()
        return kv_ok(b, folder, 0)

    def case_routing_runs():
        b, sc, ret, st, folder = routing_small()
        return st["blocks_done"] == [0]

    def case_late():
        b, sc, ret, st, folder = go(machine(), holds=trl.at(6.70), level=late_once())
        lv2 = levels(folder, 2)
        return [lv["text_set"]["place"] for lv in lv2] == [1, 2, 3, 3] and len(RESETS) == 2

    def case_freeze():
        b, sc, ret, st, folder = go(machine(), holds=trl.at(6.70), level=freeze(1))
        return any((lv.get("freeze") or {}).get("verdict") == "FREEZE" and lv.get("not_judged") == "freeze"
                   for lv in levels(folder, 3))

    def case_pair():
        return mr.margin_pair(9.42) == {"L": 7.92, "Lp": 9.42, "Lpp": 11.2}

    def case_slow():
        b, sc, ret, st, folder = go(machine(), fp=0.24, holds=trl.at(6.70))
        return bool(ret.get("refused"))

    def case_client_plugins():
        b, sc, ret, st, folder = go(machine(), holds=trl.at(6.70))
        off = [v for t, v in b.client_plugins_seen if t != "on"]  # the machine's last block (inquiry) has the plugin
        return bool(off) and all(v == mr.STEP2_PLUGINS for v in off)
    real_ts, real_reset, real_pair, real_ref = mr.Step4Mixin._text_set, mr.Step4Mixin._reset_prefix_cache, \
        mr.margin_pair, mr.refusal
    real_loads, real_refused4 = mr.search4_loads, mr.router_refused4
    real_level = mr.Step4Mixin.level
    real_client = mr.Step4Mixin._client
    for label, case, patch, unpatch in (
            ("the client of a block without the plugin loads step 3's plugin", case_client_plugins,
             lambda: setattr(mr.Step4Mixin, "_client", lambda self, *a: mc.Block._client(self, *a)),
             lambda: setattr(mr.Step4Mixin, "_client", real_client)),
            ("a replay takes the next set", case_late,
             lambda: setattr(mr.Step4Mixin, "_text_set", lambda self, place, n: mc.Block._text_set(self, place, n)),
             lambda: setattr(mr.Step4Mixin, "_text_set", real_ts)),
            ("no reset before a replay", case_late,
             lambda: setattr(mr.Step4Mixin, "_reset_prefix_cache", lambda self: None),
             lambda: setattr(mr.Step4Mixin, "_reset_prefix_cache", real_reset)),
            ("the freeze rule ignored", case_freeze,
             lambda: setattr(mr.Step4Mixin, "level", lambda self, m, **kw: mc.Block.level(self, m, **kw)),
             lambda: setattr(mr.Step4Mixin, "level", real_level)),
            ("the pair (9.42, 11.2) for L 9.42 (L and its next lighter load)", case_pair,
             lambda: setattr(mr, "margin_pair", lambda L: {"L": L, "Lp": mr.next_lighter(L),
                                                           "Lpp": mr.next_lighter(mr.next_lighter(L))}),
             lambda: setattr(mr, "margin_pair", real_pair)),
            ("a slow processor accepted", case_slow,
             lambda: setattr(mr, "refusal", lambda s, fp, uuids: None),
             lambda: setattr(mr, "refusal", real_ref)),
            ("the routing's search started at 7.92", case_routing_walk,
             lambda: setattr(mr, "search4_loads", lambda s: (mr.START_M, real_loads(s)[1])),
             lambda: setattr(mr, "search4_loads", real_loads)),
            ("the routing's floor left at 9.42", case_routing_floor,
             lambda: setattr(mr, "search4_loads", lambda s: (real_loads(s)[0], mr.FLOOR_M)),
             lambda: setattr(mr, "search4_loads", real_loads)),
            ("the choice lines counted from the log's start", case_routing_kv,
             lambda: setattr(mr.Step4Mixin, "_router_mark", lambda self: 0),
             lambda: delattr(mr.Step4Mixin, "_router_mark")),
            ("kv_aware refused, as step 2's rule refuses it", case_routing_runs,
             lambda: setattr(mr, "router_refused4", lambda policy, version: mc.router_refused(policy, version)),
             lambda: setattr(mr, "router_refused4", real_refused4)),
            ("step 2's router command put back in its module", start_reads_step4_command,
             lambda: setattr(mc, "router_command", mr.STEP2_ROUTER_COMMAND),
             lambda: setattr(mc, "router_command", mr.router_command4))):
        before = case()
        patch()
        try:
            after = case()
        finally:
            unpatch()
        check("planted defect seen: " + label, before and not after, before, after)
    print("freeze4: %s" % ("STAND-IN (freeze4.py absent): the real module must be tried" if STUB else "the real module"))
    for c in checks:
        print("%-100s %s %s" % (c[0], "ok" if c[1] else "FAILED", " ".join(str(x)[:400] for x in c[2:])
                                if not c[1] else ""))
    print("%d checks, %d failed" % (len(checks), sum(not c[1] for c in checks)))
    sys.exit(0 if all(c[1] for c in checks) and not STUB else 1)


if __name__ == "__main__":
    main()
