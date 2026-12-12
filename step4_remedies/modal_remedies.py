"""serve-ladder step4_remedies: step 4, the remedies (smaller chunks, the router's rule kv_aware on them, the
separation of reading and writing), each measured on a machine like step 2's machine 1; it can also start an MTP
setup, which was not measured.
It runs step 2's servers, router, client and hybrid traffic through step 2's launcher, which it imports
(step2_cost/modal_cost.py, with bench/modal_bench.py, step2_cost/search.py, step1_quality/kernels.py and
step1_quality/nemo_eval_core.py), and step 3's block with the plugin (step3_tail/modal_tail.py, TailBlock) for the two
kinds of block that need the plugin. A block here is a modal_cost.Block when its setup has no plugin ("tail": "off": the
client's commands are then exactly step 2's, and it loads the vLLM plugins step 2's loaded, item 7), or a TailBlock
when it has one ("tail": "on"), with step 4's additions (Step4Mixin):
  1. the servers start with VLLM_SERVER_DEV_MODE=1, only so that vLLM's /reset_prefix_cache exists (vLLM v0.34.0:
     vllm/entrypoints/launchers/api_server/routers.py:46; the variable's other effects, read in that code: the stack of
     an error in the log, cli_args.py:210, and a copy of the settings sent once at the start, v1/engine/core.py:2152);
     the client is started without it; the router and the GPU recorder, started during the servers' start,
     inherit it and do not read it (vllm-router 0.1.17's source never names it);
  2. a level run again (its client was late, or the freeze rule saw a freeze) keeps the text set of its place of
     origin, and the later levels of the server start keep the sets of theirs; the level run
     again would otherwise send texts the servers have just seen, which their prefix cache would serve: before it, each
     copy's prefix cache is emptied by POST /reset_prefix_cache, whose answer must say success (as vLLM's own sweep tool
     does between two runs, vllm/benchmarks/sweep/server.py:52-53); and once at the end of each block of a short trial
     (kind "fixed"), after its last level, so that the address is tried on this model before any machine: its answer
     is written (step4.end_of_trial_reset_ok), a failure does not fail the block (no program reads it: it is read
     by hand in the block's summary.json, with the "replay" mark of a level run again);
  3. after each judged level, the freeze rule (freeze4.signs): a level where a response stayed at least
     300 ms between two of its tokens while another program was touched (FREEZE) is marked not judged ("freeze" in
     its record, client_on_time false), so that step 2's rule runs it once more (search._level); its signs C, E, F go
     to the record of every judged level;
  4. the machine-state recorder (machine_state.py, a process of its own) from the block's start to its
     stop, into machine_state.jsonl in the block's folder;
  5. the start checks expect each setup's own options on top of the settings' (setups[*].expected_args_extra: the size
     of the chunks, the MTP's configuration);
  6. two kinds of block: "search4", step 4's search (search4_walk: long levels only, from 7.92 on the grid, at most six,
     a level run again not counted), which writes the margin pair (margin_pair) in state.json; settings may name
     another start and another floor for it ("search4_loads": {"start", "floor"}, search4_loads: the measure of the
     router's rule starts at 4.76, the load the chunks hold, and stops after its search below it); and "inquiry", the
     warm-up then long levels at 7.92 and 9.42 (places 2 and 3, sets 2 and 3), judged and written but outside F_r and
     the door (the chunks' inquiry block and the block measuring the chunk size, both with the plugin);
  7. step 4's image also holds step 3's plugin. vLLM loads every installed plugin when VLLM_PLUGINS is unset
     (vllm/plugins/__init__.py), and the client loads them too at its start (vllm/entrypoints/cli/main.py builds serve's
     options, which call load_general_plugins(): engine/arg_utils.py). So, in a block without the plugin, the servers
     and each client run get VLLM_PLUGINS with the names of vLLM's own two plugins (STEP2_PLUGINS), which loads exactly
     what step 2's loaded (its image held only those two); the router and the GPU recorder, started during the
     servers' start, inherit the variable too and do not read it; in a block with the plugin, the servers get step
     3's two names and the client nothing, as in step 3.
  8. a third rule for the router, kv_aware, on top of step 2's two (router_refused4: under vllm-router 0.1.17 only,
     the version whose rule was read, src/policies/kv_aware.rs): each request goes to the copy with the smallest
     (prompt tokens being read + the request's) x (requests in progress + 1). The router writes its choices at the
     log level debug only (one "KV prefix decision" line per choice: the copy, the request's tokens), so under
     kv_aware it is started with --log-level debug (router_command4, which step 2's Block.start then calls); each
     judged level records the count of those lines (router_kv: the choices, per outcome and per copy with the tokens
     sent to each) and the first 200 of the router's warning and error lines written during it (router_lines).
     Nothing judges them.
run4 is modal_cost.run's loop (modal_cost.py:927-1043), copied, with these differences only (its clock is modal_cost's
time, as the blocks', so that step 2's fake clock drives both in the tests):
  - before anything is written, a container whose processor is not fast (cpu_fingerprint_s at or above FAST_CPU_S) or
    whose GPUs are those named in the settings (step4.refuse_gpus: the winner's first machine) writes refusal.json in
    the run's folder and returns {"refused": ...}: the launcher calls another (launch_remedies.py);
  - the margin and exit blocks are skipped once the search stopped the machine (no load held at the floor, 9.42
    unless the settings name another, or heavier), with that reason; an inquiry block still runs;
  - the router's rule is accepted by router_refused4 (step 2's rule, plus kv_aware);
  - the exit door looks at the roles search and margin only (not inquiry);
  - state.json records the md5 of step 4's files too.
Files: as step 2 and step 3 (runs/<run_id>/ on the volume serve-ladder-results, one folder per block), plus
machine_state.jsonl in each block's folder and refusal.json for a refused container; summary.json holds "step4" (the
server environment added, the prefix-cache resets, the recorder's start and stop) and, for each judged level, "freeze".
Usage: from this folder, through launch_remedies.py (the calls to Modal and the calling again after a refusal).
"""
import collections
import hashlib
import json
import os
import re
import signal
import subprocess
import sys
import threading
import urllib.request

import modal

HERE = os.path.dirname(os.path.abspath(__file__))
for sub in ("step2_cost", "bench", "step1_quality", "step3_tail"):
    sys.path.insert(0, os.path.join(HERE, "..", sub))
sys.path.insert(0, HERE)
import modal_bench as bench  # noqa: E402,F401
import modal_cost as mc  # noqa: E402
import search  # noqa: E402
import modal_tail as tail  # noqa: E402
import freeze4  # noqa: E402
import accuracy4  # noqa: E402
import machine_state  # noqa: E402

APP = modal.App("serve-ladder-remedies")
MODELS = modal.Volume.from_name("serve-ladder-models", create_if_missing=True)
RESULTS = modal.Volume.from_name("serve-ladder-results", create_if_missing=True)
TIME_LIMIT_S = 30000  # Modal's last resort for a container: the longest timeout_s of step 4's settings, and more
STEP4_DST = "/opt/serve-ladder-step4"
RECORDER = STEP4_DST + "/machine_state.py"
RECORDER_EVERY_S = 1
FAST_CPU_S = 0.20  # a processor is fast below this cpu_fingerprint_s
DEV_MODE_ENV = "VLLM_SERVER_DEV_MODE"
PLUGINS_ENV = "VLLM_PLUGINS"
# what step 2's servers loaded: vLLM's own two plugins (its image held no other, and VLLM_PLUGINS was unset, so
# vLLM loaded every plugin installed). Step 4's image also holds step 3's two: the servers of a block without the
# plugin are given the names of vLLM's two, so that they load what step 2's loaded
STEP2_PLUGINS = "lora_filesystem_resolver,lora_hf_hub_resolver"
# the loads of the search, the lightest first; 2.83, 2.38 and 2.00 continue it by the same factor, for a search that
# starts heavier than 7.92 (from 7.92 the six levels end at 3.36)
GRID = (13.3, 11.2, 9.42, 7.92, 6.70, 5.66, 4.76, 4.00, 3.36, 2.83, 2.38, 2.00)
START_M = 7.92  # the search starts at step 2's limit, unless the settings name another start (search4_loads)
# the load of step 2's machine 1 (F_2): a remedy that holds nothing at 9.42 or heavier cannot beat it; the settings may
# name another floor (search4_loads)
FLOOR_M = 9.42
SEARCH4_LOADS = "search4_loads"  # the settings' key: {"start": a load of the grid, "floor": the start or a lighter one}
STEP2_PAIR = (7.92, 9.42)  # the pair of step 2's machine 1, at the same places and sets
MAX_LONG = 6
INQUIRY_LOADS = (7.92, 9.42)
STEP4_FILES = ("step4_remedies/modal_remedies.py", "step4_remedies/freeze4.py", "step4_remedies/machine_state.py",
               "step4_remedies/accuracy4.py",
               "step3_tail/modal_tail.py")
REFUSAL = "refusal.json"
HOMES_ROOT = "/root"  # the copies' HOME folders, /root/copy<i> as modal_cost.Block.start (a test points it elsewhere)
# the sampler (modal_bench._sampler, in the launcher's process, not the client's) also keeps the counters step 4 reads:
# the source of the prompt tokens (the separation's guard), the speculative decoding's (the MTP), NIXL's
METRICS_KEPT_STEP4 = ("vllm:prompt_tokens_by_source", "vllm:spec_decode", "vllm:nixl")
bench.METRICS_KEPT = tuple(bench.METRICS_KEPT) + METRICS_KEPT_STEP4
KV_KEY = "'kv_transfer_config': "
GUARD_SLACK = 1.01  # the separation's guard: at most one locally computed prompt token per finished request, plus 1 %
ROUTER_KV_LINE = re.compile(r"kv_transfer", re.IGNORECASE)
KV_POLICY = "kv_aware"  # the router's rule by the tokens to read (the docstring's point 8)
KV_ROUTER_VERSION = (0, 1, 17)  # the only version whose kv_aware was read and tried
# one line per choice of kv_aware, at the router's log level debug (vllm-router 0.1.17, src/policies/kv_aware.rs
# l.1313-1322), read once the colour codes are taken out (modal_cost.ANSI)
KV_DECISION = re.compile(r'KV prefix decision outcome="?([A-Za-z_]+)"? worker="?([^" ]+)"? input_tokens=(\d+) '
                         r'new_prefill_tokens=(\d+) credited_prefix_tokens=(\d+)')

# step 3's image without nsys (step 4 traces nothing): step 2's image, the plugin installed as step 3 installs it, the
# recorder, then the Python sources (added last: Modal builds nothing after them)
SOURCES = ("modal_cost", "modal_bench", "search", "kernels", "nemo_eval_core", "modal_tail", "freeze4", "accuracy4",
           "machine_state")
image_base = (bench.image
              .add_local_dir(tail.PLUGINS_SRC, tail.PLUGINS_DST, copy=True,
                             ignore=["**/__pycache__", "**/*.egg-info", "build"])
              .run_commands("pip install --no-deps %s" % tail.PLUGINS_DST, "chmod 755 %s/vllm" % tail.WRAPPER_DIR)
              .add_local_file(os.path.join(HERE, "machine_state.py"), RECORDER, copy=True))
image = image_base.add_local_python_source(*SOURCES)
# the separation's short trial only (its accuracy test): lm-eval as the NIXL probe (nixl_probe.py) and step 1 install
# it, constrained to the image's installed versions (the build fails rather than change a package vLLM depends on)
image_j = (image_base
           .run_commands("python3 -m pip freeze | grep '==' > /tmp/vllm_image_versions.txt",
                         "python3 -m pip install -c /tmp/vllm_image_versions.txt 'lm-eval[api]==0.4.13'")
           .add_local_python_source(*SOURCES))


def heavier(a, b):
    """True when load a is heavier than load b (a smaller m)."""
    return a < b


def next_lighter(m):
    """The next lighter load of the grid (a larger m); None past its lightest."""
    i = GRID.index(m)
    return GRID[i - 1] if i > 0 else None


def next_heavier(m):
    """The next heavier load of the grid (a smaller m); None past its heaviest."""
    i = GRID.index(m)
    return GRID[i + 1] if i + 1 < len(GRID) else None


def search4_loads(s):
    """(start, floor) of step 4's search for these settings: what their "search4_loads" names, else step 2's limit
    and step 2's machine 1 (START_M, FLOOR_M)."""
    named = s.get(SEARCH4_LOADS) or {}
    return named.get("start", START_M), named.get("floor", FLOOR_M)


def search4_loads_refused(named):
    """Why the settings' "search4_loads" cannot run (None when it can): exactly a start and a floor, two loads of the
    grid, the floor being the start or a lighter load (a search that holds its start never stops the machine)."""
    if not (isinstance(named, dict) and set(named) == {"start", "floor"}
            and all(not isinstance(v, bool) and isinstance(v, (int, float)) and v in GRID for v in named.values())):
        return "%s must hold exactly start and floor, two loads of step 4's grid" % SEARCH4_LOADS
    if heavier(named["floor"], named["start"]):
        return "%s: the floor must be the start or a lighter load" % SEARCH4_LOADS
    return None


def search4_walk(held, start=START_M):
    """Step 4's search as a pure walk from the load start: held(m) runs one counted long level at load m and returns
    True or False (a level run again inside it is not counted here). Returns {"levels": [(m, held)...], "L": the
    heaviest load held or None, "H": the failed load just heavier or None, "status": "ok", "below" (nothing held down
    to the grid's lightest, or within MAX_LONG levels) or "at_least" (nothing failed within MAX_LONG levels, or up to
    the grid's heaviest)}."""
    out, L, H = [], None, None
    m = start
    h = held(m)
    out.append((m, h))
    if h:
        L = m
        while len(out) < MAX_LONG and next_heavier(m) is not None:
            m = next_heavier(m)
            h = held(m)
            out.append((m, h))
            if h:
                L = m
            else:
                H = m
                break
        status = "ok" if H is not None else "at_least"
    else:
        H = m
        while len(out) < MAX_LONG and next_lighter(m) is not None:
            m = next_lighter(m)
            h = held(m)
            out.append((m, h))
            if h:
                L = m
                break
            H = m
        status = "ok" if L is not None else "below"
    return {"levels": out, "L": L, "H": H, "status": status}


def margin_pair(L, floor=FLOOR_M):
    """The margin pair (A, B) and the exit door's load for a search that held L; None when the machine stops after
    its search (L lighter than the floor, or nothing held)."""
    if L is None or heavier(floor, L):
        return None
    if L in STEP2_PAIR:
        a, b = STEP2_PAIR
    else:
        a, b = L, next_lighter(L)
    return {"L": a, "Lp": b, "Lpp": next_lighter(b)}


STEP2_ROUTER_COMMAND = mc.router_command


def router_command4(policy, ports, port=8000):
    """Step 2's router command; under kv_aware, with the router's log level raised to debug, the level at which it
    writes one line per choice (the docstring's point 8)."""
    cmd = STEP2_ROUTER_COMMAND(policy, ports, port)
    if policy == KV_POLICY and "--log-level" not in cmd:
        at = cmd.index("--worker-urls")  # that option takes every address after it
        cmd = cmd[:at] + ["--log-level", "debug"] + cmd[at:]
    return cmd


mc.router_command = router_command4  # step 2's Block.start reads the name in its module when it starts the router


def router_refused4(policy, version):
    """Why the router cannot run this rule (None when it can): step 2's rule, plus kv_aware, accepted under the one
    version whose rule was read and tried."""
    if policy == KV_POLICY:
        if mc.version_tuple(version) != KV_ROUTER_VERSION:
            return "%s was read and tried under vllm-router %s only, this container has %s" % (
                KV_POLICY, ".".join(str(x) for x in KV_ROUTER_VERSION), version)
        return None
    return mc.router_refused(policy, version)


def kv_decisions(text):
    """The router's "KV prefix decision" lines of a level (kv_aware at the log level debug, router.log written during
    it): how many, how many per outcome, and per copy chosen its choices, the tokens of their requests and those the
    router counted as new to read."""
    outcomes, workers, n = collections.Counter(), {}, 0
    for line in text.splitlines():
        m = KV_DECISION.search(mc.ANSI.sub("", line))
        if not m:
            continue
        n += 1
        outcomes[m.group(1)] += 1
        w = workers.setdefault(m.group(2), {"decisions": 0, "input_tokens": 0, "new_prefill_tokens": 0})
        w["decisions"] += 1
        w["input_tokens"] += int(m.group(3))
        w["new_prefill_tokens"] += int(m.group(4))
    return {"decisions": n, "outcomes": dict(sorted(outcomes.items())), "workers": dict(sorted(workers.items()))}


class Step4Mixin:
    """Step 4's additions to a block (the module's docstring, points 1 to 6)."""

    def _step4(self):
        return self.summary.setdefault("step4", {"server_env": {DEV_MODE_ENV: "1"}, "prefix_cache_resets": [],
                                                 "replays_in_start": 0})

    # 1 and 4: the servers' start, the recorder ------------------------------------------------------------------------
    def start(self):
        st = self._step4()
        os.makedirs(self.local, exist_ok=True)
        self._start_recorder()
        env = {DEV_MODE_ENV: "1"}
        if self.setup.get("tail") != "on":  # with the plugin, step 3's block names its own two
            env[PLUGINS_ENV] = STEP2_PLUGINS
        st["server_env"] = dict(env)
        saved = {k: os.environ.get(k) for k in env}
        os.environ.update(env)
        try:
            if self.setup.get("pd"):
                self._start_pd()
            else:
                super().start()  # the servers inherit the variable; the router and the sampler too, which do not read it
        finally:
            for k, v in saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
        st["client_env_has_dev_mode"] = DEV_MODE_ENV in os.environ  # false unless the container itself set it

    def _start_recorder(self):
        st = self._step4()
        try:
            self.recorder_log = open(os.path.join(self.local, "machine_state.err"), "w")
            self.recorder = subprocess.Popen(
                [sys.executable, RECORDER, os.path.join(self.local, "machine_state.jsonl"), str(RECORDER_EVERY_S)],
                stdout=self.recorder_log, stderr=subprocess.STDOUT, start_new_session=True)
            st["recorder"] = {"file": "machine_state.jsonl", "every_s": RECORDER_EVERY_S, "started": mc.time.time()}
        except OSError as e:  # a side measure: the block goes on and says so
            st["recorder"] = {"error": str(e)[:300]}

    def _stop_recorder(self):
        proc = getattr(self, "recorder", None)
        if proc is not None:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
                proc.wait(timeout=30)
            except Exception:  # noqa: BLE001
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except Exception:  # noqa: BLE001
                    pass
            self._step4().setdefault("recorder", {})["stopped"] = mc.time.time()
        if getattr(self, "recorder_log", None) is not None:
            self.recorder_log.close()

    def stop(self):
        self._stop_recorder()
        super().stop()

    # 5: the start checks ----------------------------------------------------------------------------------------------
    def _start_checks(self):
        extra = self.setup.get("expected_args_extra") or {}
        s, local = self.s, self.local
        expected = dict(s["start_checks"]["expected_non_default_args"], **extra)
        self.s = dict(s, start_checks=dict(s["start_checks"], expected_non_default_args=expected))
        failed = None
        try:
            if self.setup.get("pd"):
                self.local = self._pd_read_dir()  # the logs with kv_transfer_config cut out, for step 2's reader
            super()._start_checks()
        except mc.BlockFailed as e:
            failed = str(e)
        finally:
            self.s, self.local = s, local
        if self.setup.get("pd"):
            roles = self._pd_roles_checked()
            if roles:
                failed = ((failed + " | ") if failed else "start checks failed: ") + " | ".join(roles)
        if failed:
            raise mc.BlockFailed(failed)

    # the separation (setups[*].pd) ----------------------------------------------------------------------------------
    def _pd_read_dir(self):
        """The server logs with the kv_transfer_config entry cut out of each "non-default args" line (vLLM prints a
        KVTransferConfig(...) object there, which step 1's reader of the line, a Python literal, cannot parse), into a
        sub-folder; each entry's text is kept for _pd_roles_checked."""
        read_dir = os.path.join(self.local, "options_read")
        os.makedirs(read_dir, exist_ok=True)
        self.pd_entries = {}
        for i in range(len(self.ports)):
            with open(os.path.join(self.local, "server_%d.log" % i), errors="replace") as f:
                text, entry = kv_entry_out(f.read())
            self.pd_entries[i] = entry
            with open(os.path.join(read_dir, "server_%d.log" % i), "w", encoding="utf-8") as f:
                f.write(text)
        return read_dir

    def _pd_roles_checked(self):
        """Why the copies' connector and roles are not the settings' (an empty list when they are)."""
        out, checks = [], self.summary.get("start_checks") or []
        for i, want in enumerate(self.setup["pd"]["roles"]):
            entry = (getattr(self, "pd_entries", {}) or {}).get(i)
            bad = []
            if not entry:
                bad.append("no kv_transfer_config in the options line")
            else:
                if not re.search(r"kv_connector=['\"]NixlConnector['\"]", entry):
                    bad.append("kv_connector is not NixlConnector")
                if not re.search(r"kv_role=['\"]%s['\"]" % want, entry):
                    bad.append("kv_role is not %s" % want)
            if i < len(checks):
                checks[i]["kv_transfer_config"] = {"found": (entry or "")[:600], "role_wanted": want,
                                                   "differences": bad}
            out += ["copy %d: %s" % (i, b) for b in bad]
        return out

    def _start_pd(self):
        """modal_cost.Block.start (modal_cost.py:526-571) for the separation: each copy gets its own arguments and
        environment (setups[*].pd.copies: the kv-transfer-config of its role, NIXL's side channel), and the router runs
        in its separated mode (vllm-router 0.1.17: --vllm-pd-disaggregation --prefill URL --decode URL)."""
        s, setup, pd = self.s, self.setup, self.setup["pd"]
        os.makedirs(self.local, exist_ok=True)
        mc._write_json(os.path.join(self.local, "settings.json"), dict(s, block=self.spec))
        self._gpus_empty()
        self._start_gpu_clocks()
        args = s["formats"][self.model["format"]]
        t0 = mc.time.time()
        self.homes = []
        for i in range(setup["copies"]):
            port = 8001 + i
            env = dict(os.environ, VLLM_HTTP_TIMEOUT_KEEP_ALIVE=str(bench.SERVER_KEEP_ALIVE_S))
            env.update(pd["copies"][i].get("env") or {})
            env["CUDA_VISIBLE_DEVICES"] = str(i)
            env["HOME"] = os.path.join(HOMES_ROOT, "copy%d" % i)  # as modal_cost.Block.start: own compile caches
            os.makedirs(env["HOME"], exist_ok=True)
            self.homes.append(env["HOME"])
            cmd = ["vllm", "serve", self.model["dir"], "--served-model-name", s["served_model_name"], "--port", str(port)]
            self.logs.append(open(os.path.join(self.local, "server_%d.log" % i), "w"))
            self.procs.append(mc.subprocess.Popen(cmd + args + list(pd["copies"][i]["args"]), stdout=self.logs[-1],
                                                  stderr=mc.subprocess.STDOUT, env=env, start_new_session=True))
            self.ports.append(port)
        deadline = t0 + min(s["server_ready_s"], max(60, self.left()))
        healthy = all(bench._wait_healthy(p, deadline, proc) for p, proc in zip(self.ports, self.procs))
        self.summary["steps"]["servers_ready_s"] = round(mc.time.time() - t0)
        self.entry_port = self.ports[0]
        self.summary["vllm_reported"] = self._reported()
        if not healthy:
            raise mc.BlockFailed("servers not healthy (dead process or deadline)")
        self._start_checks()
        self.logs.append(open(os.path.join(self.local, "router.log"), "w"))
        self.procs.append(mc.subprocess.Popen(pd_router_command(s["router"]["policy"], self.ports), stdout=self.logs[-1],
                                              stderr=mc.subprocess.STDOUT, start_new_session=True))
        self.entry_port = 8000
        if not bench._wait_healthy(8000, mc.time.time() + 120, self.procs[-1]):
            raise mc.BlockFailed("router not healthy")
        self.stop_sampler = threading.Event()
        self.sampler = threading.Thread(target=bench._sampler, daemon=True,
                                        args=(self.ports, os.path.join(self.local, "metrics_samples.jsonl"),
                                              self.stop_sampler))
        self.sampler.start()
        self.save()

    def _pd_guard(self, out):
        """The separation's guard, on one level of the separation: on the copy that writes (the last port), at most one
        prompt token computed locally per finished request, plus 1 %, read in the sampler's counters over the level's
        window; and no warning or error line of the router about kv_transfer during it. Returns what it found."""
        path = os.path.join(self.local, "metrics_samples.jsonl")
        port = self.ports[-1]
        local = counter_delta(path, port, "vllm:prompt_tokens_by_source", {"source": "local_compute"},
                              out["t0"], out["t1"])
        done = counter_delta(path, port, "vllm:request_success", {}, out["t0"], out["t1"])
        router = [l for l in (out.get("router_lines") or []) if ROUTER_KV_LINE.search(l)]
        ok = local is not None and done is not None and local <= done * GUARD_SLACK and not router
        return {"local_compute_tokens": local, "finished_requests": done, "router_lines": router[:5], "ok": ok}

    # 2: the set of a level run again, and the prefix cache ------------------------------------------------------------
    def _text_set(self, place, n):
        return super()._text_set(place - self._step4()["replays_in_start"], n)

    def _is_replay(self, m, kind):
        levels = self.summary["steps"]["levels"]
        if not levels or kind in ("warmup", "fingerprint"):
            return False
        last = levels[-1]
        return (last.get("sec_multiplier") == m and last.get("kind") == kind and last.get("client_on_time") is False
                and not last.get("errors"))

    def _reset_prefix_cache(self, why="before a level run again"):
        """POST /reset_prefix_cache on each copy (not the router); each answer must say success: tried up to five times,
        5 s apart (vLLM refuses while blocks are still held); else the block fails."""
        rec = {"t": mc.time.time(), "why": why, "copies": []}
        ok_all = True
        for port in self.ports:
            ok, answer = False, None
            for _attempt in range(5):
                req = urllib.request.Request("http://127.0.0.1:%d/reset_prefix_cache" % port, data=b"", method="POST")
                try:
                    with urllib.request.urlopen(req, timeout=60) as r:
                        answer = json.loads(r.read() or b"{}")
                    ok = answer.get("success") is True
                except Exception as e:  # noqa: BLE001
                    answer = {"error": str(e)[:200]}
                if ok:
                    break
                mc.time.sleep(5)
            rec["copies"].append({"port": port, "success": ok, "answer": answer})
            ok_all = ok_all and ok
        self._step4()["prefix_cache_resets"].append(rec)
        if not ok_all:
            raise mc.BlockFailed("the prefix cache could not be emptied before a level run again")

    # 3: the freeze rule -----------------------------------------------------------------------------------------------
    def _client(self, cmd, log_name, timeout, seed):
        """Step 2's client run (or step 3's), with VLLM_PLUGINS set to step 2's two plugins in a block without the
        plugin, so that the client loads what step 2's loaded (item 7). The variable is put back as it was after the
        run; another process started meanwhile would only load vLLM's own two plugins."""
        if self.setup.get("tail") == "on":
            return super()._client(cmd, log_name, timeout, seed)
        saved = os.environ.get(PLUGINS_ENV)
        os.environ[PLUGINS_ENV] = STEP2_PLUGINS
        try:
            return super()._client(cmd, log_name, timeout, seed)
        finally:
            if saved is None:
                os.environ.pop(PLUGINS_ENV, None)
            else:
                os.environ[PLUGINS_ENV] = saved

    def level(self, m, seconds=None, requests=None, max_concurrency=None, kind="fixed"):
        """One level. A "fixed" level (a short trial's) that was not judged (late client, freeze, guard) is run
        again once, as search._level runs a machine's long level again; not judged twice, the block fails."""
        out = self._level4(m, seconds=seconds, requests=requests, max_concurrency=max_concurrency, kind=kind)
        if kind == "fixed" and out.get("client_on_time") is False and not out.get("errors"):
            first = out
            out = self._level4(m, seconds=seconds, requests=requests, max_concurrency=max_concurrency, kind=kind)
            if out.get("client_on_time") is False and not out.get("errors"):
                why = ", ".join(sorted({lv.get("not_judged") or "late client" for lv in (first, out)}))
                raise mc.BlockFailed("a level was not judged twice in a row at m = %g (%s)" % (m, why))
        return out

    def _level4(self, m, seconds=None, requests=None, max_concurrency=None, kind="fixed"):
        st = self._step4()
        self.router_mark4 = self._router_mark()
        if self._is_replay(m, kind):
            st["replays_in_start"] += 1
            self._reset_prefix_cache()
        out = super().level(m, seconds=seconds, requests=requests, max_concurrency=max_concurrency, kind=kind)
        if kind in ("warmup", "fingerprint"):
            return out
        out["origin_place"] = (out["text_set"] or {}).get("place")
        out["replay"] = self._is_replay_record(out)
        path = os.path.join(self.local, out["name"] + ".json")
        try:
            with open(path) as f:
                result = json.load(f)
            signs = freeze4.signs(result, [t["timestamp"] for t in mc.TRACE], m,
                               tokens_per_chunk_max=self.setup.get("tokens_per_chunk_max", 1))
        except Exception as e:  # noqa: BLE001  (a result the rule cannot read: written, the level is not judged)
            signs = {"verdict": "unreadable", "error": str(e)[:300]}
        out["freeze"] = signs
        # the rise of the container's throttling counters over the level (never raises)
        out["throttled"] = machine_state.throttle_rise(os.path.join(self.local, "machine_state.jsonl"), out["t0"],
                                                      out["t1"])
        if signs.get("verdict") in ("FREEZE", "unreadable"):
            out["client_on_time"] = False  # step 2's rule runs it once more (search._level)
            out["holds"] = None
            out["not_judged"] = "freeze" if signs.get("verdict") == "FREEZE" else "freeze rule unreadable"
        if self._kv_router():  # the docstring's point 8: recorded, never judged
            out["router_lines"] = self._router_lines_since(out)
            out["router_kv"] = self._router_kv_since()
        if self.setup.get("pd"):
            out["router_lines"] = self._router_lines_since(out)
            out["guard"] = self._pd_guard(out)
            if not out["guard"]["ok"] and not out.get("not_judged"):
                out["client_on_time"] = False
                out["holds"] = None
                out["not_judged"] = "guard"
        self.save()
        return out

    def _router_lines_since(self, out):
        """The router's warning and error lines written during the level (from the mark taken before it)."""
        path = os.path.join(self.local, "router.log")
        mark = getattr(self, "router_mark4", None)
        if mark is None or not os.path.exists(path):
            return []
        with open(path, "rb") as f:
            f.seek(mark)
            text = f.read().decode(errors="replace")
        return [mc.ANSI.sub("", l).strip()[:300] for l in text.splitlines() if mc.ROUTER_WARNING.search(l)
                or mc.ROUTER_ERROR.search(l)][:200]

    def _kv_router(self):
        """True when this block's router runs kv_aware (two copies behind step 2's router command)."""
        return (self.s["router"]["policy"] == KV_POLICY and self.setup["copies"] > 1 and not self.setup.get("pd"))

    def _router_kv_since(self):
        """The router's choices written during the level (kv_decisions, from the mark taken before it)."""
        path = os.path.join(self.local, "router.log")
        mark = getattr(self, "router_mark4", None)
        if mark is None or not os.path.exists(path):
            return None
        with open(path, "rb") as f:
            f.seek(mark)
            return kv_decisions(f.read().decode(errors="replace"))

    def _is_replay_record(self, out):
        levels = self.summary["steps"]["levels"]
        return len(levels) >= 2 and self._is_replay_of(levels[-2], out)

    @staticmethod
    def _is_replay_of(before, out):
        return (before.get("sec_multiplier") == out.get("sec_multiplier") and before.get("kind") == out.get("kind")
                and before.get("client_on_time") is False and not before.get("errors"))

    def _counted(self, m, kind, levels):
        """One counted level, run again once when it was not judged (late client or freeze); BlockFailed with the reason
        when it fails twice or has failed requests."""
        try:
            return search._level(self.measure, m, kind, self.s["slo_ms"], levels)
        except search.Stop as e:
            last = levels[-2:] if len(levels) >= 2 else levels
            why = ", ".join(sorted({lv.get("not_judged") or ("late client" if lv.get("client_on_time") is False
                                                                 else "errors") for lv in last}))
            raise mc.BlockFailed("a level had failed requests" if str(e) == "errors"
                                 else "a level was not judged twice in a row at m = %g (%s)" % (m, why))

    def long_level(self, m, traffic="texts"):
        self.traffic = traffic
        try:
            self._counted(m, "long", [])
        finally:
            self.traffic = "texts"

    # 6: the kinds search4 and inquiry ---------------------------------------------------------------------------------
    def run(self):
        kind = self.spec["kind"]
        if kind == "accuracy":
            return self._accuracy()
        if kind not in ("search4", "inquiry"):
            out = super().run()
            if kind == "fixed":  # a short trial's block: the address of a replay tried once at its end
                try:
                    self._reset_prefix_cache(why="the end of a short trial's block")
                    ok = True
                except mc.BlockFailed:
                    ok = False
                self._step4()["end_of_trial_reset_ok"] = ok
            return out
        s = self.s
        w = s["warmup_level"]
        fingerprint = self.first_in_container and self.setup_name == s["schedule"][0]["setup"]
        self.role = "warmup"
        self.level(w[0], seconds=w[1], kind="fingerprint" if fingerprint else "warmup")
        levels = []
        if kind == "search4":
            self.role = "search"
            start, floor = search4_loads(s)
            walk = search4_walk(lambda m: self._counted(m, "long", levels), start)
            pair = margin_pair(walk["L"], floor)
            rec = {"walk": [[m, h] for m, h in walk["levels"]], "L_r": walk["L"], "H_r": walk["H"],
                   "status": walk["status"], "pair": pair}
            self.summary["search4"] = rec
            st4 = self.state.setdefault("step4", {})
            st4["search4"] = rec
            if pair is None:
                st4["stop_after_search"] = ("no load held at %g or heavier (L_r %s): the machine stops after "
                                            "its search" % (floor, walk["L"]))
            elif not self.state.get("margin_loads"):
                self.state["margin_loads"] = dict(pair, H=walk["H"])
        else:
            self.role = "inquiry"
            for m in INQUIRY_LOADS:
                self._counted(m, "long", levels)


def pd_router_command(policy, ports, port=8000):
    """The router in its separated mode (vllm-router 0.1.17: router_args.py l.282-300): the first copy reads, the last
    writes; the settings' policy, retries disabled, as step 2's router_command."""
    return (["vllm-router", "--host", "127.0.0.1", "--port", str(port), "--policy", policy, "--disable-retries",
             "--vllm-pd-disaggregation", "--prefill", "http://127.0.0.1:%d" % ports[0],
             "--decode", "http://127.0.0.1:%d" % ports[-1]])


def kv_entry_out(log_text):
    """(the log's text with the kv_transfer_config entry cut out of each "non-default args" line, the text of that
    entry in the last such line or None): the entry's value ends at its closing bracket (vLLM prints a
    KVTransferConfig(...) object), or at the next comma or closing brace outside any bracket."""
    lines, entry = log_text.split("\n"), None
    for n, line in enumerate(lines):
        m = mc.core.NON_DEFAULT.search(line)
        if m is None:
            continue
        text = m.group(1)
        k = text.find(KV_KEY)
        if k < 0:
            continue
        v, depth, end = k + len(KV_KEY), 0, None
        for j in range(v, len(text)):
            c = text[j]
            if c in "([{":
                depth += 1
            elif c in ")]}":
                if depth == 0:  # the dict's own closing brace
                    end = j
                    break
                depth -= 1
                if depth == 0:
                    end = j + 1
                    break
            elif c == "," and depth == 0:
                end = j
                break
        if end is None:
            continue
        entry = text[v:end]
        if text[end:end + 2] == ", ":
            cut = text[:k] + text[end + 2:]
        elif text[k - 2:k] == ", ":
            cut = text[:k - 2] + text[end:]
        else:
            cut = text[:k] + text[end:]
        lines[n] = line[:m.start(1)] + cut + line[m.end(1):]
    return "\n".join(lines), entry


def counter_delta(samples_path, port, name, labels, t0, t1):
    """The rise of a counter (summed over its lines that carry the labels given) on one copy between the last sample at
    or before t0 and the first at or after t1, from the sampler's file; None without both samples."""
    try:
        with open(samples_path) as f:
            rows = [json.loads(l) for l in f if l.strip().endswith("}")]
    except OSError:
        return None

    def value(r):
        tot, seen = 0.0, False
        for line in r.get("lines", []):
            metric, _, v = line.rpartition(" ")
            key = metric.split("{")[0]
            if key not in (name, name + "_total"):
                continue
            if all(('%s="%s"' % (a, b)) in metric for a, b in labels.items()):
                tot += float(v)
                seen = True
        return tot if seen else None
    series = [(r["t"], value(r)) for r in rows if r.get("port") == port and "lines" in r]
    before = [v for t, v in series if t <= t0 and v is not None]
    after = [v for t, v in series if t >= t1 and v is not None]
    return after[0] - before[-1] if before and after else None


class _AccuracyMixin:
    """The kind "accuracy" (the separation's short trial): the probe's trial request, then lm-eval gsm8k
    (200 questions, 5-shot, 100 in flight) through the router, then each copy's /metrics; no trace level. The rule is
    computed on the PC (accuracy4.rule) from this block and the reference's (the same block on step 2's setup)."""

    def _accuracy(self):
        self.role = "accuracy"
        base = "http://127.0.0.1:%d/v1" % self.entry_port
        j = {"limit": accuracy4.LIMIT, "ports": list(self.ports)}
        self.summary["accuracy"] = j
        try:
            j["datasets"] = accuracy4.copy_gsm8k()
        except OSError as e:
            j["datasets_error"] = str(e)[:300]
            self.save()
            raise mc.BlockFailed("step 1's gsm8k files could not be copied")
        before = []
        for port in self.ports:  # the start checks' five questions are counted already: the rule reads the rise
            before.append(accuracy4.BEFORE % port)
            with open(os.path.join(self.local, before[-1]), "w") as f:
                f.write(accuracy4.metrics(port))
        j["trial_request"] = accuracy4.simple_prompt(base)
        self.save()
        budget = int(self.left()) - 300
        if not j["trial_request"].get("ok"):
            j["lm_eval"] = {"skipped": "the trial request failed"}
        elif budget < 180:
            j["lm_eval"] = {"skipped": "deadline"}
        else:
            j["lm_eval"] = accuracy4.lm_eval(base, self.local, budget, tokenizer=self.model["dir"])
        names = []
        for port in self.ports:
            name = "metrics_%d.txt" % port
            with open(os.path.join(self.local, name), "w") as f:
                f.write(accuracy4.metrics(port))
            names.append(name)
        self.save(names + before + [n for n in (accuracy4.RESULTS_FILE, accuracy4.SAMPLES_FILE, "lm_eval.log")
                           if os.path.exists(os.path.join(self.local, n))])


Step4Mixin._accuracy = _AccuracyMixin._accuracy


class Step4Block(Step4Mixin, mc.Block):
    """A block without the plugin: step 2's block with step 4's additions."""


class Step4TailBlock(Step4Mixin, tail.TailBlock):
    """A block with the plugin: step 3's block with step 4's additions."""


def make_block(s, k, spec, run_dir_vol, state, first_in_container, deadline):
    """modal_cost.run's loop builds its blocks by the name Block: here, by setup, a block with or without the plugin."""
    cls = Step4TailBlock if s["setups"][spec["setup"]].get("tail") == "on" else Step4Block
    return cls(s, k, spec, run_dir_vol, state, first_in_container, deadline)


def _md5(path):
    try:
        with open(path, "rb") as f:
            return hashlib.md5(f.read()).hexdigest()
    except OSError:
        return None


def step4_md5():
    """The md5 of step 4's files that run: next to this file in the container (/root, where Modal puts the sources,
    as modal_cost._code_md5 reads step 2's), else in the project's folders (the PC)."""
    out = {}
    for name in STEP4_FILES:
        flat = os.path.join(HERE, os.path.basename(name))
        out[name] = _md5(flat) if os.path.exists(flat) else _md5(os.path.join(HERE, "..", name))
    return out


def gpu_uuids():
    return sorted(l.split(",")[1].strip() for l in mc._nvidia_smi("index,uuid") if "," in l)


def refusal(s, fp, uuids):
    """Why this container must not run (None when it may): its processor is not fast, or its GPUs are those the
    settings refuse (the winner's first machine)."""
    if not isinstance(fp, (int, float)) or fp >= FAST_CPU_S:
        return "processor not fast: cpu_fingerprint_s %s, fast below %s" % (fp, FAST_CPU_S)
    bad = set((s.get("step4") or {}).get("refuse_gpus") or [])
    common = sorted(bad & set(uuids))
    if common:  # one card in common is enough: the same host
        return "the same GPUs as the first machine: %s" % ", ".join(common)
    return None


def door_open4(s, state):
    """The exit door (step 2's rule, modal_cost.door_open) on the roles search and margin only."""
    if s.get("door_open"):
        return True
    loads = mc.margin_loads(s, state)
    if not loads:
        return False
    for k in state.get("blocks_done", []):
        for role, levels in state.get("block_levels", {}).get(str(k), {}).items():
            if role not in ("search", "margin"):
                continue
            if any(lv["m"] == loads["Lp"] and lv["holds"] is False for lv in mc.counted_levels(levels, role)):
                return True
    return False


def run4(s, run_id):
    """modal_cost.run's loop with step 4's differences (the module's docstring)."""
    deadline = mc.time.time() + s["timeout_s"]
    os.makedirs(mc.LOCAL, exist_ok=True)
    vol = os.path.join(mc.RESULTS_DIR, "runs", run_id)
    state_path = os.path.join(vol, "state.json")
    RESULTS.reload()
    fp = mc.cpu_fingerprint()
    uuids = gpu_uuids()
    why = refusal(s, fp, uuids)
    if why:
        os.makedirs(vol, exist_ok=True)
        mc._write_json(os.path.join(vol, REFUSAL), {"run_id": run_id, "refused": why, "cpu_fingerprint_s": fp,
                                                     "gpus": uuids, "time": mc.time.strftime("%Y-%m-%d %H:%M:%S")})
        RESULTS.commit()
        return {"run_id": run_id, "refused": why, "cpu_fingerprint_s": fp, "gpus": uuids}
    mc.cpu_fingerprint = lambda: fp  # the state records the value that let the container run
    settings_md5 = hashlib.md5(json.dumps(s, sort_keys=True).encode()).hexdigest()
    if os.path.exists(state_path):
        state = json.load(open(state_path))
        if state["settings_md5"] != settings_md5:
            return {"error": "run_id used before with other settings"}
        if mc.relaunched(state):
            state["containers"].append({"start": mc.time.strftime("%Y-%m-%d %H:%M:%S"),
                                        "stopped": "started again by Modal: stopped before any block; a new "
                                                   "machine needs a new run_id"})
            mc._write_json(os.path.join(mc.LOCAL, "state.json"), state)
            mc._commit(mc.LOCAL, vol, ["state.json"])
            return {"run_id": run_id, "error": "started again by Modal: stopped"}
    else:
        state = {"run_id": run_id, "settings_md5": settings_md5, "blocks_done": [], "blocks_failed": {},
                 "levels_run": 0, "block_levels": {}, "containers": []}
    state["router_version"] = mc.router_version()
    state["containers"].append({"start": mc.time.strftime("%Y-%m-%d %H:%M:%S"),
                                "gpus": mc._nvidia_smi("index,uuid,name,pci.bus_id,clocks.max.sm,memory.total"),
                                "cpu_model": mc.bench._cpu_model(), "cpu_count": os.cpu_count(),
                                "code_md5": mc._code_md5(), "step4_md5": step4_md5(),
                                "open_files_limit": mc._raise_open_files(), "cpu_fingerprint_s": mc.cpu_fingerprint()})
    mc._write_json(os.path.join(mc.LOCAL, "settings.json"), s)
    inputs, bad = mc._check_inputs(s)
    state["containers"][-1]["inputs"] = inputs
    refused = router_refused4(s["router"]["policy"], state["router_version"])
    if bad or refused:
        state["containers"][-1]["error"] = "; ".join(
            (["inputs differ from the settings: %s" % ", ".join(bad)] if bad else []) + ([refused] if refused else []))
        mc._write_json(os.path.join(mc.LOCAL, "state.json"), state)
        mc._commit(mc.LOCAL, vol, ["settings.json", "state.json"])
        return state
    mc.TRACE = mc._trace_times(s["trace"])
    mc._write_json(os.path.join(mc.LOCAL, "state.json"), state)
    mc._commit(mc.LOCAL, vol, ["settings.json", "state.json"])
    first = True
    broke, in_a_row = [], 0
    for k, spec in enumerate(s["schedule"]):
        key = str(k)
        if k in state["blocks_done"]:
            continue
        skip = None
        stop4 = (state.get("step4") or {}).get("stop_after_search")
        if state.get("stopped"):
            skip = "the machine stopped: " + state["stopped"]
        elif in_a_row >= 2:
            skip = "two blocks in a row broke twice: the machine stops"
        elif spec["setup"] in broke:
            skip = "its setup broke twice on this machine"
        elif spec["kind"] in ("margin", "exit") and stop4:
            skip = stop4
        elif spec["kind"] in ("margin", "exit") and not mc.margin_loads(s, state):
            skip = "no margin loads: the search gave no limit"
        elif spec["kind"] == "exit" and not door_open4(s, state):
            skip = "the exit door is closed: no run failed at Lp"
        if skip:
            state.setdefault("blocks_skipped", {})[key] = skip
            continue
        if deadline - mc.time.time() - 300 < s["server_ready_s"]:
            state.setdefault("blocks_cut", {})[key] = "not enough container time left to start this block"
            continue

        def build(attempt, k=k, spec=spec):
            block = make_block(s, k, spec, vol, state, first, deadline)
            if os.path.exists(block.vol):
                os.rename(block.vol, "%s.failed-%s" % (block.vol, mc.time.strftime("%Y%m%d-%H%M%S")))
                RESULTS.commit()
            if os.path.isdir(block.local):
                os.rename(block.local, "%s.failed-%s" % (block.local, mc.time.strftime("%Y%m%d-%H%M%S")))
            state["block_levels"].pop(str(k), None)
            return block

        def on_end(block):
            block.stop()
            block.summary["end"] = mc.time.strftime("%Y-%m-%d %H:%M:%S")
            if os.path.isdir(block.local):
                block.summary["vllm_reported"] = block._reported()
                block.save()
            state["block_levels"][str(block.k)] = block.long_levels()
            mc._write_json(os.path.join(mc.LOCAL, "state.json"), state)
            mc._commit(mc.LOCAL, vol, ["state.json"])

        try:
            error = mc.run_block_twice(build, state, on_end)
        except mc.TextsExhausted as e:
            state["stopped"] = "texts exhausted: " + str(e)
            state.setdefault("blocks_cut", {})[key] = "texts exhausted: " + str(e)
            mc._write_json(os.path.join(mc.LOCAL, "state.json"), state)
            mc._commit(mc.LOCAL, vol, ["state.json"])
            first = False
            continue
        first = False
        if error is None:
            state["blocks_done"].append(k)
            in_a_row = 0
        elif key not in state.get("blocks_retried", {}):
            state.setdefault("blocks_cut", {})[key] = "failed once, no time left to run it again: " + error
            in_a_row = 0
        elif deadline - mc.time.time() - 300 < 60:
            state.setdefault("blocks_cut", {})[key] = "its second attempt ran out of container time: " + error
            in_a_row = 0
        else:
            state["blocks_failed"][key] = error
            broke.append(spec["setup"])
            in_a_row += 1
        mc._write_json(os.path.join(mc.LOCAL, "state.json"), state)
        mc._commit(mc.LOCAL, vol, ["state.json"])
    state["door_open"] = door_open4(s, state)
    state["end"] = mc.time.strftime("%Y-%m-%d %H:%M:%S")
    mc._write_json(os.path.join(mc.LOCAL, "state.json"), state)
    mc._commit(mc.LOCAL, vol, ["state.json"])
    return {k: state.get(k) for k in ("run_id", "blocks_done", "blocks_failed", "margin_loads", "door_open",
                                      "stopped", "levels_run", "end", "step4")}


def _install():
    """modal_cost's names that its blocks and helpers read are pointed at this module's volumes."""
    mc.RESULTS = RESULTS
    mc.MODELS = MODELS


@APP.function(image=image, gpu="B200:2", cpu=32, memory=262144, timeout=TIME_LIMIT_S, single_use_containers=True,
              volumes={"/models": MODELS, "/results": RESULTS})
def run(s, run_id):
    _install()
    return run4(s, run_id)


@APP.function(image=image_j, gpu="B200:2", cpu=32, memory=262144, timeout=TIME_LIMIT_S, single_use_containers=True,
              volumes={"/models": MODELS, "/results": RESULTS})
def run_j(s, run_id):
    """run, with lm-eval in the image: the separation's short trial (its accuracy blocks)."""
    _install()
    return run4(s, run_id)
