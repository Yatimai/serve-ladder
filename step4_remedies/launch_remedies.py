"""serve-ladder step4_remedies: the local launcher of step 4's containers.
prepare() refuses, before any call, a launch whose files differ from the freeze file (step 3's rule, modal_tail.prepare:
the files the container runs and this launcher's own three (launch_remedies.py, and make_step4_settings.py and
check_english.py, which it imports), FROZEN here, and the settings file must be in its table with their md5; step 2's
settings, a data file, are held by their md5, STEP2_SETTINGS_MD5), whose folder or settings hold a French word
(check_english.french_in: everything step 4 publishes is in English), whose run name is not the settings' name (with _
for -) followed by _<yyyymmdd>_<n>, or whose settings check_step4_settings refuses.
launch() then calls the container (modal_remedies.run, by .spawn(), so that it runs without the PC once accepted) and
waits for its verdict:
  - a refused container (its processor is not fast, or its GPUs are the winner's first machine) returns at once with
    {"refused": ...} and writes refusal.json: the launcher calls another, under the next run name (n + 1), after a pause
    (PAUSE_S; PAUSE_SAME_GPUS_S after a refusal for the same GPUs: Modal once gave the same machine to two calls 17 s
    apart), never before the refused call has returned (two B200 at most at once);
  - a container still running WAIT_S after the call is looked for on the volume: state.json in its run folder means it
    was accepted: the launcher prints its run name and call id and returns, without ever cancelling the call;
    refusal.json means it was refused (the launcher waits for the call to return, then calls another); neither within
    LOOK_S: the launcher stops and says so (the call goes on; what to do next is decided by hand);
  - a call that fails (Modal refuses it, or the container fails) stops the launcher.
At most MAX_TRIES calls; after the last refusal nothing more is called. Each call is written as one JSON
line in the log file given, with its run name, its verdict and the times.
Usage (from this folder, client modal 1.6.3; --detach, so that the app outlives this client once a container runs):
  PYTHONDONTWRITEBYTECODE=1 modal run --detach launch_remedies.py::main --settings ../settings/step4-<name>.json --run-id step4_<name>_<yyyymmdd>_<n>
      --freeze <freeze file> --log <log file>
The PC stays on until the launcher returns (an accepted container then runs alone).
A search alone (settings named step4-search-routing-<chunk size>): the routing's machine cut after its first block, the
search from 4.76, on the chunks' setup of that size behind kv_aware; no margin block, no exit block. It explores a
chunk size; nothing it measures is published.
"""
import json
import os
import re
import sys
import time

import modal

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import modal_remedies as mr  # noqa: E402
from make_step4_settings import MTP_CONFIG, pd_setup  # noqa: E402
import check_english  # noqa: E402

tail = mr.tail
mc = mr.mc
MAX_TRIES = 10
WAIT_S = 300  # a refusal comes back within this time (the container's start, the processor's measure, the GPUs)
LOOK_S = 1800  # after WAIT_S, how long the launcher looks for state.json or refusal.json on the volume
LOOK_EVERY_S = 20
PAUSE_S = 15
PAUSE_SAME_GPUS_S = 180
FROZEN = mr.STEP4_FILES + ("step3_tail/tail_plugins/bin/vllm", "step3_tail/tail_plugins/pyproject.toml",
                           "step3_tail/tail_plugins/serve_ladder_tail/__init__.py",
                           "step3_tail/tail_plugins/serve_ladder_tail/finished.py",
                           "step3_tail/tail_plugins/serve_ladder_tail/steps.py",
                           "step3_tail/tail_plugins/serve_ladder_tail/writer.py",
                           "step2_cost/modal_cost.py", "step2_cost/search.py", "bench/modal_bench.py",
                           "bench/hybrid_trace.py", "step1_quality/kernels.py", "step1_quality/nemo_eval_core.py",
                           "step4_remedies/launch_remedies.py", "step4_remedies/make_step4_settings.py",
                           "step4_remedies/check_english.py")
KINDS4 = ("search4", "inquiry", "accuracy")
# step 2's server options, the reference of every format: machine 1's settings as it ran (current schema)
STEP2_SETTINGS = os.path.join(HERE, "..", "data", "step2", "step2_machine1_20261201_1", "run_summary.json")
STEP2_SETTINGS_MD5 = "7dfb8b689298b68b8ff365187be28c3d"  # md5sum of that file (a data file: not in the freeze table)
STEP2_FORMAT = "nvfp4-step1"
# the blocks each kind of container runs (the guard of the settings: no block more, none less)
LONG_792 = {"m": 7.92, "requests": 4005}
LONG_476 = {"m": 4.76, "requests": 4000}  # the first level of the routing's search (ROUTING_SEARCH), as a machine runs it
# the routing's machine (the router's rule kv_aware on the chunks' setup): its search starts at the load the chunks
# hold, 4.76, and the machine stops after its search when it holds nothing at 4.76 or heavier
ROUTING_SEARCH = {"start": 4.76, "floor": 4.76}
TEMPLATES = {
    "trial": [("fixed", [LONG_792])],
    "trial_routing": [("fixed", [LONG_476])],
    "trial_separation": [("fixed", [LONG_792]), ("fixed", [[7.92, 120]]), ("accuracy", None), ("accuracy", None)],
    "size": [("inquiry", None)],
    "machine": [("search4", None)] + [("margin", None)] * 5 + [("exit", None)] * 5,
    "search_routing": [("search4", None)],
    "machine_chunks": [("search4", None)] + [("margin", None)] * 5 + [("exit", None)] * 5 + [("inquiry", None)],
    "second_machine": [("margin", None)] * 5 + [("exit", None)] * 5}
# the setup each block runs on, per template, as setup_sort names it: "r" the remedy's setup without
# the plugin, "x" the remedy's with the plugin (the chunks' inquiry block), "t" step 2's with the plugin (the size
# block), "2" step 2's (the accuracy reference)
SETUPS_OF = {"trial": "r", "trial_routing": "r", "trial_separation": "rrr2", "size": "t", "machine": "r" * 11,
             "search_routing": "r",
             "machine_chunks": "r" * 11 + "x", "second_machine": "r" * 10}
BLOCK_KEYS = {"kind", "setup", "levels"}  # what a block of step 4's settings holds: no "runs", no "gap"


def setup_sort(setup):
    """What a setup is, from what it says of itself: a remedy's ("r" without the plugin, "x" with it) or step 2's
    ("2" without the plugin, "t" with it)."""
    if setup.get("remedy"):
        return "x" if setup.get("tail") == "on" else "r"
    return "t" if setup.get("tail") == "on" else "2"


def template_of(name):
    """The template of the blocks for a settings name (step4-size, step4-trial-<remedy>, step4-<remedy>,
    step4-<remedy>-m2, step4-search-routing-<chunk size>), or None for a name step 4 does not know."""
    if name == "step4-size":
        return "size"
    if search_size(name) is not None:
        return "search_routing"
    if name.endswith("-m2"):
        return "second_machine"
    if name == "step4-trial-separation":
        return "trial_separation"
    if name == "step4-trial-routing":
        return "trial_routing"
    if name.startswith("step4-trial-"):
        return "trial"
    if name == "step4-chunks":
        return "machine_chunks"
    if name in ("step4-mtp", "step4-separation", "step4-routing"):
        return "machine"
    return None


def search_size(name):
    """The chunk size a search alone names (step4-search-routing-<size>), or None for any other name."""
    m = re.fullmatch(r"step4-search-routing-([1-9]\d*)", name if isinstance(name, str) else "")
    return int(m.group(1)) if m else None


def allowed_extra(setup):
    """The options a setup may add to step 2's format, from what the setup says it is."""
    extra = []
    if setup.get("tail") == "on":
        extra.append(["--enable-per-request-metrics"])
    if setup.get("remedy") in ("chunks", "routing"):  # the routing runs on the chunks' setup
        size = (setup.get("expected_args_extra") or {}).get("max_num_scheduled_tokens")
        extra.append(["--max-num-scheduled-tokens", str(size)])
    if setup.get("remedy") == "mtp":
        extra.append(["--speculative-config", MTP_CONFIG])
    return extra


def format_differences(fmt, step2, setup):
    """Why a setup's format is not step 2's plus its own options (an empty list when it is): the format must start
    with step 2's options, in their order, then hold exactly the options allowed_extra gives, in its order."""
    if fmt[:len(step2)] != step2:
        return ["the format does not start with step 2's options"]
    rest, want = fmt[len(step2):], [x for e in allowed_extra(setup) for x in e]
    return [] if rest == want else ["options beyond step 2's: %s, allowed: %s" % (rest, want)]


def check_step4_settings(s, run_id, step2=None):
    """Refuse, before paying, step-4 settings that step 2's and step 3's checks (on a copy where step 4's kinds are
    named as theirs) or the checks below find unable to run as written."""
    copy = json.loads(json.dumps(s))
    loads, loads_error = s.get("margin_loads"), None
    if loads is not None:  # the winner's second machine: its pair is the grid's; step 2's is L x margin_step
        on_grid = isinstance(loads, dict) and set(loads) == {"L", "H", "Lp", "Lpp"} and loads["L"] in mr.GRID
        pair = mr.margin_pair(loads["L"]) if on_grid else None
        step = copy.get("margin_step")
        if not pair or any(loads[k] != pair[k] for k in ("L", "Lp", "Lpp")):
            loads_error = ("margin_loads must be exactly L, H, Lp, Lpp, with the pair and the door's load of step "
                           "4's grid for L (modal_remedies.margin_pair)")
        elif isinstance(step, (int, float)) and not isinstance(step, bool) and step > 1:
            copy["margin_loads"] = mc.loads_from_limit(loads["L"], loads["H"], step)  # step 2's rule, for its check
    for b in copy.get("schedule", []):
        if b.get("kind") == "search4":
            b["kind"] = "search"
        elif b.get("kind") == "inquiry":
            b["kind"] = "fixed"
            b["levels"] = [{"m": m, "requests": copy.get("long_min_requests", 4000)} for m in mr.INQUIRY_LOADS]
        elif b.get("kind") == "accuracy":
            b["kind"] = "drop"  # no trace level: left out of step 2's checks, its setup checked below
    copy["schedule"] = [b for b in copy.get("schedule", []) if b.get("kind") != "drop"]
    router = s.get("router")
    kv = isinstance(router, dict) and router.get("policy") == mr.KV_POLICY
    if kv:  # step 2's check knows its own two rules: it reads the copy with one of them, the real one is checked below
        copy["router"] = dict(router, policy="power_of_two")
    mtp = [n for n, f in copy.get("formats", {}).items() if "--speculative-config" in f]
    saved = mc.FORBIDDEN_OPTIONS
    if mtp:  # --speculative-config is allowed in the MTP's format only, checked below
        mc.FORBIDDEN_OPTIONS = tuple(o for o in saved if o != "--speculative-config")
    try:
        errors = tail.check_tail_settings(copy, run_id)
    finally:
        mc.FORBIDDEN_OPTIONS = saved
    mtp_formats = {copy["models"][st["model"]]["format"] for st in copy.get("setups", {}).values()
                   if st.get("remedy") == "mtp" and st.get("model") in copy.get("models", {})}
    if set(mtp) - mtp_formats:
        errors.append("--speculative-config is allowed in the format of an MTP setup only, not in %s"
                      % ", ".join(sorted(set(mtp) - mtp_formats)))
    if loads_error:
        errors.append(loads_error)
    if kv and mr.router_refused4(router["policy"], router.get("version")):
        errors.append("router: " + mr.router_refused4(router["policy"], router.get("version")))
    routing = any(st.get("remedy") == "routing" for st in s.get("setups", {}).values() if isinstance(st, dict))
    ran = [s.get("setups", {}).get(b.get("setup")) for b in s.get("schedule", []) if isinstance(b, dict)]
    if kv != routing or (kv and not all(isinstance(st, dict) and st.get("remedy") == "routing" for st in ran)):
        errors.append("the router's rule %s goes with the remedy routing, and that remedy with that rule"
                      % mr.KV_POLICY)
    if kv and any(st.get("pd") for st in s.get("setups", {}).values() if isinstance(st, dict)):
        errors.append("the router's rule %s does not go with the separation" % mr.KV_POLICY)
    kinds = [b.get("kind") for b in s.get("schedule", [])]
    named = s.get(mr.SEARCH4_LOADS)
    size = search_size(s.get("name"))
    if size is not None:  # a search alone: the size its name gives is the size its setup runs
        sizes = [(st.get("expected_args_extra") or {}).get("max_num_scheduled_tokens") if isinstance(st, dict) else None
                 for st in ran]
        if sizes != [size]:
            errors.append("a search alone runs one block on the chunk size its name gives (%d), not %s" % (size, sizes))
    if s.get("name") == "step4-routing" or size is not None:
        if named != ROUTING_SEARCH:
            errors.append("the routing's machine names its search's loads: %s must be %s"
                          % (mr.SEARCH4_LOADS, json.dumps(ROUTING_SEARCH, sort_keys=True)))
    elif mr.SEARCH4_LOADS in s:
        errors.append("only the routing's machine names its search's loads (%s)" % mr.SEARCH4_LOADS)
    if mr.SEARCH4_LOADS in s and mr.search4_loads_refused(named):
        errors.append(mr.search4_loads_refused(named))
    if "search4" in kinds and s.get("margin_loads"):
        errors.append("a machine with a search4 block takes its margin loads from its search, not from the settings")
    if "search4" in kinds and kinds.index("search4") != 0:
        errors.append("the search4 block must be the machine's first")
    if "accuracy" in kinds and not any(st.get("pd") for st in s.get("setups", {}).values()):
        errors.append("accuracy blocks go with the separation's short trial only")
    for k, b in enumerate(s.get("schedule", [])):
        if b.get("kind") == "accuracy" and b.get("setup") not in s.get("setups", {}):
            errors.append("block %d: an accuracy block names no known setup" % k)
    for k, b in enumerate(s.get("schedule", [])):
        if b.get("kind") == "inquiry" and s["setups"].get(b.get("setup"), {}).get("tail") != "on":
            errors.append("block %d: an inquiry block needs a setup with the plugin (tail on)" % k)
        if b.get("kind") in ("margin", "exit") and "search4" not in kinds and not s.get("margin_loads"):
            errors.append("block %d: margin or exit without a search4 block needs the settings' margin_loads" % k)
    for name, st in s.get("setups", {}).items():
        extra = st.get("expected_args_extra")
        if extra is not None and not isinstance(extra, dict):
            errors.append("%s: expected_args_extra must be a dict" % name)
    tpl = template_of(s.get("name", ""))
    sched = [(b.get("kind"), b.get("levels")) for b in s.get("schedule", [])]
    if tpl is None:
        errors.append("the settings' name is none of step 4's")
    elif sched != [(k, lv) for k, lv in TEMPLATES[tpl]]:
        errors.append("the blocks are not those expected for %s (%s)" % (s.get("name"), tpl))
    else:
        sorts = "".join(setup_sort(s.get("setups", {}).get(b.get("setup"), {})) for b in s["schedule"])
        own = {b.get("setup") for b, c in zip(s["schedule"], sorts) if c == "r"}
        if sorts != SETUPS_OF[tpl] or len(own) != (0 if tpl == "size" else 1):
            errors.append("the blocks' setups are not those expected for %s (%s): %s on %d remedy setups, expected "
                          "%s on one" % (s.get("name"), tpl, sorts, len(own), SETUPS_OF[tpl]))
    for k, b in enumerate(s.get("schedule", [])):
        more = sorted(set(b) - BLOCK_KEYS)
        if more:  # step 2's check accepts random runs on any block and a gap on a margin block: none in step 4
            errors.append("block %d: keys beyond kind, setup and levels: %s" % (k, ", ".join(more)))
    if step2 is not None:
        for name, st in s.get("setups", {}).items():
            model = s.get("models", {}).get(st.get("model"), {})
            for d in format_differences(s.get("formats", {}).get(model.get("format"), []), step2, st):
                errors.append("%s: %s" % (name, d))
            pd = st.get("pd")
            if pd and pd != pd_setup():
                errors.append("%s: the roles, the copies' options or their environment are not the separation's "
                              "(make_step4_settings.pd_setup)" % name)
    if not isinstance(s.get("timeout_s"), int) or s["timeout_s"] > mr.TIME_LIMIT_S:
        errors.append("timeout_s must be an integer of at most %d" % mr.TIME_LIMIT_S)
    return errors


def prepare(settings_path, run_id, freeze_path, root=None):
    """The settings, once the frozen files, the run's name and the settings have passed; SystemExit otherwise. It
    calls nothing at Modal."""
    saved = tail.FROZEN, tail.PROJECT
    tail.FROZEN = FROZEN
    try:
        bad = tail.frozen_differences(tail.frozen_files(freeze_path), settings_path, tail.ROOT if root is None else root)
    finally:
        tail.FROZEN, tail.PROJECT = saved
    if bad:
        raise SystemExit("refused: the files differ from the freeze file: %s" % ", ".join(bad))
    french = check_english.french_in(os.path.join(tail.ROOT if root is None else root, tail.PROJECT,
                                                  os.path.basename(HERE)), [settings_path])
    if french:
        raise SystemExit("refused: French words in step 4's folder or settings (check_english.py): %s"
                         % "; ".join(french[:5]))
    with open(settings_path) as f:
        s = json.load(f)
    name = str(s.get("name", "")).replace("-", "_")
    if not re.fullmatch(re.escape(name) + r"_\d{8}_[1-9]\d*", run_id or ""):
        raise SystemExit("refused: the run's name must be %s_<yyyymmdd>_<n>, not %s" % (name, run_id))
    if mr._md5(STEP2_SETTINGS) != STEP2_SETTINGS_MD5:
        raise SystemExit("refused: step 2's settings (%s) are not the file whose md5 the launcher holds"
                         % STEP2_SETTINGS)
    with open(STEP2_SETTINGS) as f:
        step2 = json.load(f)["settings"]["formats"][STEP2_FORMAT]
    errors = check_step4_settings(s, run_id, step2=step2)
    if errors:
        raise SystemExit("refused: " + "; ".join(errors))
    return s


def next_run_id(run_id):
    head, n = run_id.rsplit("_", 1)
    return "%s_%d" % (head, int(n) + 1)


def folder_names(volume, run_id):
    """The names in the run's folder on the volume; empty without the folder."""
    try:
        return {os.path.basename(e.path) for e in volume.listdir("runs/%s" % run_id)}
    except Exception:  # noqa: BLE001  (no folder yet)
        return set()


def look(volume, run_id):
    """What the run's folder holds on the volume: "state" (state.json: accepted), "refused" (refusal.json) or None."""
    names = folder_names(volume, run_id)
    if mr.REFUSAL in names:
        return "refused"
    if "state.json" in names:
        return "state"
    return None


def launch(s, run_id, log_path, fn=None, volume=None, sleep=time.sleep, now=time.time):
    """The calls, until a container is accepted or MAX_TRIES refusals; returns the accepted run name, or None."""
    if fn is None:  # the function with lm-eval in its image only for a run with accuracy blocks
        base = mr.run_j if any(b.get("kind") == "accuracy" for b in s["schedule"]) else mr.run
        fn = base.with_options(gpu=s["gpu"], cpu=s["cpu"], memory=s["memory_mib"], timeout=s["timeout_s"])
    volume = volume if volume is not None else mr.RESULTS
    with open(log_path, "a"):  # a log file that cannot be written stops the launcher before any call
        pass
    pause = 0
    for attempt in range(1, MAX_TRIES + 1):
        if pause:
            sleep(pause)
        t0 = now()
        rec = {"attempt": attempt, "run_id": run_id, "call_utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime(t0))}
        if folder_names(volume, run_id):  # a name used before: an old refusal.json would hide an accepted container
            rec["verdict"] = "the run's folder already exists on the volume: nothing is called; take a number not used"
            _log(log_path, rec, t0, now)
            return None
        try:
            call = fn.spawn(s, run_id)
            rec["call_id"] = getattr(call, "object_id", None)
        except Exception as e:  # noqa: BLE001
            rec["verdict"] = "call failed: %s: %s" % (type(e).__name__, e)
            _log(log_path, rec, t0, now)
            return None
        verdict, result = "running", None
        try:
            result = call.get(timeout=WAIT_S)
            verdict = "refused" if isinstance(result, dict) and result.get("refused") else "returned"
        except TimeoutError:
            verdict = "running"
        except Exception as e:  # noqa: BLE001
            rec["verdict"] = "container failed: %s: %s" % (type(e).__name__, e)
            rec["on_volume"] = look(volume, run_id)  # "state": the container was accepted and may still run
            _log(log_path, rec, t0, now)
            return None
        if verdict == "running":
            seen, t_look = None, now()
            while seen is None and now() - t_look < LOOK_S:
                seen = look(volume, run_id)
                if seen is None:
                    sleep(LOOK_EVERY_S)
            if seen == "state":
                rec["verdict"] = "accepted"
                _log(log_path, rec, t0, now)
                return run_id
            if seen is None:
                rec["verdict"] = "neither state.json nor refusal.json %d s after the call: the launcher stops" % (
                    WAIT_S + LOOK_S)
                _log(log_path, rec, t0, now)
                return None
            try:  # refused while the launcher was looking: its call returns soon
                result = call.get(timeout=WAIT_S)
            except Exception as e:  # noqa: BLE001
                rec["verdict"] = "refused, but its call did not return: %s: %s" % (type(e).__name__, e)
                _log(log_path, rec, t0, now)
                return None
            verdict = "refused"
        if verdict == "returned":
            rec["verdict"] = "returned at once without a refusal: %s" % json.dumps(result)[:500]
            _log(log_path, rec, t0, now)
            return None
        rec["verdict"] = "refused"
        rec["refused"] = (result or {}).get("refused")
        rec["cpu_fingerprint_s"] = (result or {}).get("cpu_fingerprint_s")
        _log(log_path, rec, t0, now)
        pause = PAUSE_SAME_GPUS_S if "same GPUs" in str(rec["refused"]) else PAUSE_S
        run_id = next_run_id(run_id)
    _log(log_path, {"verdict": "%d refusals: nothing more is called" % MAX_TRIES}, now(), now)
    return None


def _log(path, rec, t0, now):
    rec = dict(rec, seconds=round(now() - t0, 1))
    with open(path, "a") as f:
        f.write(json.dumps(rec, sort_keys=True) + "\n")
    print(json.dumps(rec, sort_keys=True), flush=True)


def detached(argv):
    """True when `modal run` was given --detach (or -d): without it, the app stops when this launcher returns, and the
    accepted container with it (modal 1.6.3, runner.py:328-333 and 411)."""
    return bool({"--detach", "-d"} & set(argv))


@mr.APP.local_entrypoint()
def main(settings: str, run_id: str, freeze: str, log: str):
    if not detached(sys.argv):
        raise SystemExit("refused: launch with `modal run --detach` (without it the app stops, and the accepted "
                         "container with it, when this launcher returns)")
    s = prepare(settings, run_id, freeze)
    accepted = launch(s, run_id, log)
    print("accepted: %s" % accepted if accepted else
          "no container accepted: check `modal app list` before any new launch", flush=True)
