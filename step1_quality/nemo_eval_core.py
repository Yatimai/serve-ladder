"""serve-ladder, step 1: the parts of modal_nemo_eval.py
that need neither Modal nor a GPU, so that the PC's tests can run them (test_nemo_eval_parts.py).

What lives here:
  - the start checks: the relaunch guard (as modal_cost.relaunched), the GPUs counted, the settings
    checked before anything is paid (check_settings);
  - the tool's environment: NVIDIA's image Env field plus this project's additions
    (nemo_run's home per launch, no GPU), nothing inherited from the vLLM image; and its comparison with
    NVIDIA's;
  - the tool's settings files: a stage's copy of a frozen config_ef.yaml (limit_samples, max_new_tokens, and, for
    stage 0's resume test only, parallelism), with every difference listed (config_differences);
  - MMLU-Pro's second sample: the drawn lines of the prepared test file, written in the drawn order;
  - the copy of the output folders: each file copied whole under a temporary name, then renamed; the
    relay's and litellm's caches left out (SQLite and pickle files, not copied while written); a finished seed's
    deleted -async file deleted on the volume too, once its finished file is there whole; a folder put on the volume
    under a temporary name, then renamed; and the resume: the files put back into an empty folder, a last line
    without its end of line removed (the tool reads each line with json.loads, without a guard), a finished file
    found beside its -async dropped (the tool writes it again);
  - the answers written per launch, for the count of the requests the tool sent again;
  - one launch of the tool (nemo-evaluator run_eval) in its own process group, started once its relay port is free as
    the tool tests it (a relaunch in the same container may find it still in TIME_WAIT), stopped with the groups its
    descendants started, and the gate that starts the other
    launches only once the second-sample launch has finished its own data preparation: both MMLU-Pro launches run
    `ns prepare_data mmlu-pro`, which rewrites the same test.jsonl in the nemo_skills package ("wt"), so the seed-0
    launch must not read it while the seed-1 launch rewrites it;
  - the progress line (answers done, tokens of the finished answers, the oldest request still open, retries); the
    memory, as the container's kernel counts it (meminfo_used_bytes) and as the sum of the processes' resident memory;
  - the server's start lines: its "non-default args", its KV cache pages, the kernels; the triton files holding the
    stochastic-rounding instruction.
Nothing here prints or keeps a question's text (hashes and counts only).
"""
import hashlib
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import time

ROOT = "/root/m1"  # the container's working folder (local disk)
OUT_ROOT = ROOT + "/out"  # the tool's output folders, one per launch: fixed in the frozen config_ef.yaml files
WORK_ROOT = ROOT + "/work"  # per launch: the config_ef.yaml of the stage, the tool's log, the relay's log
LAUNCHES = ("mmlu_pro_seed1", "mmlu_pro", "gpqa", "ifbench")  # the second sample starts first (see the gate)
EXCLUDED_DIRS = ("cache", "response_stats_cache", "litellm_cache")  # relay and litellm caches, never copied hot
RUN_ID = re.compile(r"^[a-z0-9][a-z0-9_.-]{2,80}$")
STAGES = ("guard", "stage0", "dry_run", "measure")


def md5_file(path, block=1 << 24):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(block), b""):
            h.update(chunk)
    return h.hexdigest()


def md5_tree(root):
    """{relative path: md5} of every file under root (sorted), skipping nothing."""
    out = {}
    for d, _, names in os.walk(root):
        for n in sorted(names):
            p = os.path.join(d, n)
            if os.path.isfile(p):
                out[os.path.relpath(p, root)] = md5_file(p)
    return dict(sorted(out.items()))


def write_json(path, data):
    """Write JSON aside, then rename: a copy taken meanwhile never holds half a file."""
    tmp = path + ".part"
    with open(tmp, "w") as f:
        json.dump(data, f, indent=1, sort_keys=True, default=str)
    os.replace(tmp, path)


def count_lines(path):
    n = 0
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            n += chunk.count(b"\n")
    return n


# start checks -----------------------------------------------------------------------------------------------------
def relaunched(state):
    """As step2_cost/modal_cost.py relaunched: a run name runs in one container only; a container
    that finds an earlier container in state.json was started again by Modal (a preemption): it stops at once."""
    return bool(state.get("containers"))


def begin_run(vol_run_dir, s, run_id, stage, commit, now=lambda: time.strftime("%Y-%m-%d %H:%M:%S")):
    """The first step of every container, on the run folder of the volume (already reloaded):
    returns ("new", state) after writing state.json with this container and committing at once; ("relaunched",
    state) after adding "started again by Modal: stopped" to it (only state.json is touched); ("other", None) when
    the run name was used with other settings or another stage (nothing is touched)."""
    state_path = os.path.join(vol_run_dir, "state.json")
    settings_md5 = hashlib.md5(json.dumps(s, sort_keys=True).encode()).hexdigest()
    if os.path.exists(state_path):
        with open(state_path) as f:
            state = json.load(f)
        if state.get("settings_md5") != settings_md5 or state.get("stage") != stage:
            return "other", None
        if relaunched(state):
            state["containers"].append({"start": now(), "stopped": "started again by Modal: stopped; a resume "
                                                                   "is a new run"})
            write_json(state_path, state)
            commit()
            return "relaunched", state
    os.makedirs(vol_run_dir, exist_ok=True)
    state = {"run_id": run_id, "stage": stage, "settings_md5": settings_md5, "containers": [{"start": now()}]}
    write_json(state_path, state)
    commit()
    return "new", state


def gpus_from_nvidia_smi(run=subprocess.run):
    """The GPU names nvidia-smi lists; [] when the command is missing, fails or hangs (stage 0 has no GPU)."""
    try:
        r = run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True, text=True,
                timeout=120)
    except (OSError, subprocess.SubprocessError):
        return []
    if r.returncode != 0:
        return []
    return [line.strip() for line in r.stdout.splitlines() if line.strip()]


def gpu_mismatch(stage_spec, names):
    """None if the container has the GPUs of its stage (none at stage 0, one B200 after), else the reason."""
    want = stage_spec["gpus_expected"]
    if len(names) != want:
        return "%d GPU(s) found, %d expected" % (len(names), want)
    if want and not all(stage_spec["gpu_name"] in n for n in names):
        return "GPU name(s) %s, %s expected" % (names, stage_spec["gpu_name"])
    return None


def _missing(d, keys, where):
    return ["%s.%s missing" % (where, k) for k in keys if k not in d]


def check_settings(s, run_id, stage, code_dir):
    """Refuse, before anything is paid, settings that cannot run as written (the launcher and the container both run
    this). code_dir holds the frozen config files (step1_quality/ on the PC, the code folder in the image)."""
    errors = _missing(s, ("name", "app_name", "stages", "model", "server", "tool", "datasets", "seed1", "rule",
                          "phrases", "probe_s", "copy_every_s"), "settings")
    if errors:
        return errors
    if not RUN_ID.match(run_id or ""):
        errors.append("run_id must be lower case letters, digits, '_', '.', '-' (3 to 81 characters)")
    if stage not in STAGES:
        errors.append("stage must be one of %s" % (STAGES,))
        return errors
    spec_name = "stage0" if stage == "guard" else stage
    spec = s["stages"].get(spec_name)
    if spec is None:
        return errors + ["stages.%s missing" % spec_name]
    errors += _missing(spec, ("gpu", "cpu", "memory_mib", "timeout_s", "gpus_expected", "gpu_name"), spec_name)
    for name in LAUNCHES:
        launch = s["tool"]["launches"].get(name)
        if launch is None:
            errors.append("tool.launches.%s missing" % name)
            continue
        path = os.path.join(code_dir, launch["config"])
        if not os.path.exists(path):
            errors.append("%s: config file %s missing" % (name, launch["config"]))
        elif md5_file(path) != launch["md5"]:
            errors.append("%s: config file %s differs from its frozen md5" % (name, launch["config"]))
    if stage in ("dry_run", "measure"):  # frozen after stage 0 (its record), required before a GPU is rented
        if s["datasets"]["mmlu_pro"].get("md5") is None:
            errors.append("datasets.mmlu_pro.md5 is not frozen yet (stage 0 records it)")
        for rel, want in s["datasets"]["prepared"].items():
            if want.get("md5") is None:
                errors.append("datasets.prepared[%s].md5 is not frozen yet (stage 0 records it)" % rel)
    if stage == "measure" and s["phrases"].get("frozen_by_author") is not True:
        errors.append("the sentences are not frozen (phrases.frozen_by_author)")
    return errors


# the tool's environment ----------------------------------------------------------------------------------------------
def tool_env(s, launch, hf_home, log_dir):
    """The environment of one launch of NVIDIA's tool: exactly the Env field of NVIDIA's image, plus HOME,
    the offline switches, HF_HOME on the local copy of the datasets, telemetry off, the launch's own relay port,
    the relay's JSON log, a dummy API key (no token); nemo_run's home, one per launch (two launches started in
    the same second would otherwise collide on ~/.nemo_run/experiments/<name>/<name>_<second>),
    outside the work folders copied to the volume; and no GPU for the tool, as in NVIDIA's container (no --gpus).
    Nothing comes from the vLLM image's environment."""
    t = s["tool"]
    env = dict(t["nvidia_env"])
    env.update({"HOME": "/root", "HF_HOME": hf_home, "HF_HUB_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1",
                "NEMO_EVALUATOR_TELEMETRY_LEVEL": "0", "ADAPTER_PORT": str(t["launches"][launch]["adapter_port"]),
                "NEMO_EVALUATOR_LOG_DIR": log_dir, "NEMORUN_HOME": os.path.join(ROOT, "nemo_run_home", launch),
                "CUDA_VISIBLE_DEVICES": "", t["dummy_key_name"]: t["dummy_key_value"]})
    return env


def env_differences(env, s):
    """How a tool environment differs from NVIDIA's image Env field: [] when it holds every NVIDIA value unchanged and
    only the additions the settings allow; else the differences, named (values of the added keys are not kept)."""
    nv = s["tool"]["nvidia_env"]
    allowed = set(s["tool"]["env_added"]) | {s["tool"]["dummy_key_name"]}
    out = ["%s changed" % k for k, v in nv.items() if env.get(k) != v]
    out += ["%s added, not allowed" % k for k in env if k not in nv and k not in allowed]
    out += ["%s missing" % k for k in allowed if k not in env]
    return sorted(out)


# the tool's settings files -------------------------------------------------------------------------------------------
def config_differences(theirs, ours, path=""):
    """Every difference between two parsed settings files, as (dotted path, theirs, ours), sorted."""
    out = []
    if isinstance(theirs, dict) and isinstance(ours, dict):
        for k in sorted(set(theirs) | set(ours), key=str):
            p = "%s.%s" % (path, k) if path else str(k)
            if k not in theirs:
                out.append((p, "<absent>", ours[k]))
            elif k not in ours:
                out.append((p, theirs[k], "<absent>"))
            else:
                out += config_differences(theirs[k], ours[k], p)
    elif theirs != ours or type(theirs) is not type(ours):
        out.append((path, theirs, ours))
    return out


def set_path(d, dotted, value):
    keys = dotted.split(".")
    cur = d
    for k in keys[:-1]:
        cur = cur.setdefault(k, {})
    cur[keys[-1]] = value


def stage_config(frozen_path, changes, out_path):
    """Write a stage's copy of a frozen config_ef.yaml with `changes` ({dotted path: value}); returns the list of its
    differences with the frozen file (they must be exactly `changes`)."""
    import yaml
    with open(frozen_path) as f:
        frozen = yaml.safe_load(f)
    ours = json.loads(json.dumps(frozen))
    for k, v in changes.items():
        set_path(ours, k, v)
    with open(out_path, "w") as f:
        yaml.safe_dump(ours, f, default_flow_style=False, sort_keys=True)
    return [list(x) for x in config_differences(frozen, ours)]


# MMLU-Pro's second sample ------------------------------------------------------------------------------------------
def write_second_sample(test_jsonl, indices, out_path):
    """The lines of NVIDIA's prepared MMLU-Pro test file at the drawn indices, in that order, bytes unchanged;
    returns (md5 of the written file, number of lines of the test file)."""
    with open(test_jsonl, "rb") as f:
        lines = f.read().splitlines(keepends=True)
    if not lines or not lines[-1].endswith(b"\n"):
        raise ValueError("the prepared test file is empty or its last line has no end of line")
    with open(out_path + ".part", "wb") as f:
        for i in indices:
            f.write(lines[i])
    os.replace(out_path + ".part", out_path)
    return md5_file(out_path), len(lines)


# copies to the volume, and the resume ----------------------------------------------------------------------------
def _walk_files(root, exclude=EXCLUDED_DIRS):
    for d, dirs, names in os.walk(root):
        dirs[:] = sorted(x for x in dirs if x not in exclude)
        for n in sorted(names):
            if not n.endswith(".part"):
                yield os.path.join(d, n)


def copy_tree(src, dst, seen=None, exclude=EXCLUDED_DIRS):
    """Copy every file of src to dst: each one whole under <name>.part, then renamed; the caches
    left out; only files whose size or mtime changed since the last copy (seen, updated in place). Then a -async
    file gone from src while its finished output exists in src (a finished seed) is removed from dst too, but only
    once that finished output is in dst with the size it has in src (a seed that ends during the copy would
    otherwise leave dst with neither file until the next copy). Returns the relative paths
    copied and removed."""
    seen = {} if seen is None else seen
    copied, removed = [], []
    for p in _walk_files(src, exclude):
        rel = os.path.relpath(p, src)
        try:
            st = os.stat(p)
        except FileNotFoundError:  # a -async file renamed meanwhile
            continue
        sig = (st.st_size, st.st_mtime_ns)
        target = os.path.join(dst, rel)
        if seen.get(rel) == sig and os.path.exists(target):
            continue
        os.makedirs(os.path.dirname(target), exist_ok=True)
        try:
            shutil.copyfile(p, target + ".part")
        except FileNotFoundError:
            continue
        os.replace(target + ".part", target)
        seen[rel] = sig
        copied.append(rel)
    if os.path.isdir(dst):
        for p in list(_walk_files(dst, exclude)):
            rel = os.path.relpath(p, dst)
            if not rel.endswith(".jsonl-async") or os.path.exists(os.path.join(src, rel)):
                continue
            finished = rel[:-len("-async")]
            try:
                done = os.path.getsize(os.path.join(dst, finished)) == os.path.getsize(os.path.join(src, finished))
            except FileNotFoundError:  # not finished in src, or not yet copied to dst
                done = False
            if done:
                os.remove(p)
                seen.pop(rel, None)
                removed.append(rel)
    return copied, removed


def put_folder(src, dst):
    """Copy a whole folder to dst under <dst>.part, then rename it: a copy cut in its middle
    leaves only <dst>.part, removed by the next call before it starts again, never a dst that looks complete."""
    part = dst + ".part"
    if os.path.exists(part):
        shutil.rmtree(part)
    shutil.copytree(src, part)
    os.rename(part, dst)


def drop_unterminated_last_line(path):
    """Remove a last line without its end of line (a -async file copied while written); returns the bytes removed."""
    with open(path, "rb") as f:
        data = f.read()
    if not data or data.endswith(b"\n"):
        return 0
    keep = data.rfind(b"\n") + 1
    with open(path + ".part", "wb") as f:
        f.write(data[:keep])
    os.replace(path + ".part", path)
    return len(data) - keep


def restore_outputs(src, dst):
    """The first step of a resume: put the files of a cut pass (src, copied from the volume) into an empty
    output folder (dst), a last line without its end of line removed from every -async file, so that the tool skips
    the finished answers (++skip_filled). A finished file found beside its -async may have been copied while the
    tool wrote it (it writes the finished file in place, then deletes the -async): it is dropped, and the tool
    writes it again from the -async. Returns, per file, its md5 as copied and, if changed,
    after the cut; a dropped finished file is marked dropped_unsure_finished."""
    if os.path.exists(dst) and os.listdir(dst):
        raise ValueError("the output folder of a resume must be empty: %s" % dst)
    record = {}
    for p in _walk_files(src):
        rel = os.path.relpath(p, src)
        target = os.path.join(dst, rel)
        os.makedirs(os.path.dirname(target), exist_ok=True)
        shutil.copyfile(p, target)
        entry = {"md5_copied": md5_file(target)}
        if rel.endswith(".jsonl-async"):
            entry["bytes_removed"] = drop_unterminated_last_line(target)
            if entry["bytes_removed"]:
                entry["md5_after"] = md5_file(target)
        record[rel] = entry
    for rel in sorted(record):
        finished = rel[:-len("-async")]
        if rel.endswith(".jsonl-async") and finished in record:
            os.remove(os.path.join(dst, finished))
            record[finished]["dropped_unsure_finished"] = True
    return record


OUTPUT_FILE = re.compile(r"^output(-rs\d+)?\.jsonl(-async)?$")  # NeMo Skills' output files (verdicts.py reads them)


def answer_lines(out_root, names):
    """The answers written so far per launch (for the count of the requests sent again): per seed, the lines of
    its finished file or of its -async file, the larger when both are there (the tool writes the finished file in
    place, then deletes the -async)."""
    out = {}
    for n in names:
        per_seed = {}
        for p in _walk_files(os.path.join(out_root, n)):
            if not OUTPUT_FILE.match(os.path.basename(p)):
                continue
            stem = p[:-len("-async")] if p.endswith("-async") else p
            try:
                per_seed[stem] = max(per_seed.get(stem, 0), count_lines(p))
            except FileNotFoundError:  # a -async file deleted meanwhile
                continue
        out[n] = sum(per_seed.values())
    return out


def requests_sent_again(finished_before, finished_after, answers_before, answers_after):
    """The requests NVIDIA's tool sent again, counted on the server's side: the requests
    the server finished during the pass (vllm:request_success_total, every finish reason, read before and after)
    minus the answers the pass wrote (answer_lines before and after). An internal check, not published. A request
    still running at the end is not counted; nor is a first attempt that its client cut before its end (vLLM 0.34.0
    does not count an aborted request there: vllm/v1/engine/async_llm.py abort, output_processor.py
    abort_requests): only a first attempt that went on to its end is seen. None
    when a counter could not be read."""
    out = {"finished_before": finished_before, "finished_after": finished_after,
           "answers_before": answers_before, "answers_after": answers_after, "sent_again": None}
    if None in (finished_before, finished_after, answers_before, answers_after):
        return out
    out["finished_during"] = finished_after - finished_before
    out["answers_written"] = sum(answers_after.values()) - sum(answers_before.values())
    out["sent_again"] = out["finished_during"] - out["answers_written"]
    return out


# one launch of the tool -------------------------------------------------------------------------------------------
def read_proc_table(proc="/proc"):
    """{pid: (ppid, argv)} of the processes visible in /proc."""
    table = {}
    for name in os.listdir(proc):
        if not name.isdigit():
            continue
        try:
            with open(os.path.join(proc, name, "stat"), "rb") as f:
                stat = f.read().decode(errors="replace")
            ppid = int(stat[stat.rindex(")") + 2:].split()[1])
            with open(os.path.join(proc, name, "cmdline"), "rb") as f:
                argv = [a.decode(errors="replace") for a in f.read().split(b"\0") if a]
        except (OSError, ValueError, IndexError):
            continue
        table[int(name)] = (ppid, argv)
    return table


def descendants(pid, table):
    out, todo = [], [pid]
    while todo:
        cur = todo.pop()
        for p, (ppid, argv) in table.items():
            if ppid == cur:
                out.append((p, argv))
                todo.append(p)
    return out


def runs_ns_eval(argv):
    """True for the `ns eval ...` process (python /opt/venv/bin/ns eval ..., or ns eval ...)."""
    for i, a in enumerate(argv[:-1]):
        if os.path.basename(a) == "ns" and argv[i + 1] == "eval":
            return True
    return False


def _alive(pid, proc="/proc"):
    """True while the process exists and is not a zombie."""
    try:
        with open(os.path.join(proc, str(pid), "stat"), "rb") as f:
            stat = f.read().decode(errors="replace")
        return stat[stat.rindex(")") + 2:].split()[0] != "Z"
    except (OSError, ValueError, IndexError):
        return False


# A relay's port can stay taken after its connections close: a connection the relay's side closed first stays in
# TIME_WAIT on that port, 60 s on Linux (61.0 s measured on a PC). A relaunch of stage 0 in the same container
# found both its relay ports taken with nothing of the cut launches left alive: TIME_WAIT is the likely cause;
# how long it lasts under gVisor is read at the next stage 0 (each cut's start and end, cut_at, and the relaunch's
# port_wait_s).
PORT_WAIT_S = 180


def port_free(host, port):
    """The tool's own test of its relay port (nemo_evaluator 0.2.3, adapters/server.py lines 422 to 440): a plain
    bind, without SO_REUSEADDR, so a port still in TIME_WAIT counts as taken, as it does for the tool."""
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        s.bind((host, port))
        return True
    except OSError:
        return False
    finally:
        s.close()


def wait_port_free(host, port, limit_s, sleep=time.sleep, clock=time.time):
    """Seconds waited until port_free(host, port), tested every second; None if still taken after limit_s."""
    t0 = clock()
    while True:
        if port_free(host, port):
            return round(clock() - t0, 1)
        if clock() - t0 >= limit_s:
            return None
        sleep(1.0)


class Launch:
    """One `nemo-evaluator run_eval --run_config <config_ef.yaml>` in its own process group (stopped by SIGTERM then
    SIGKILL to its group and to the groups its descendants started), its output in tool.log."""

    def __init__(self, name, cmd, env, work_dir):
        self.name, self.cmd, self.env, self.work_dir = name, cmd, env, work_dir
        self.proc, self.log, self.rc, self.t0, self.t1 = None, None, None, None, None
        self.groups, self.left_alive = [], []
        self.port_wait_s = None

    def start(self, port_limit_s=None):
        """Starts the launch once its relay port is free as the tool tests it (a relaunch in the same container may
        find the port of the launch before it still in TIME_WAIT); a port still taken after PORT_WAIT_S, or after
        port_limit_s when that is shorter (the time left before the pass's deadline): not started, its exit code says
        why, so the pass treats it as a launch ended in error."""
        os.makedirs(self.work_dir, exist_ok=True)
        self.log = open(os.path.join(self.work_dir, "tool.log"), "w")
        self.log.write("$ %s\n" % " ".join(self.cmd))
        self.log.flush()
        port = self.env.get("ADAPTER_PORT")
        if port:
            host = self.env.get("ADAPTER_HOST", "localhost")
            limit = PORT_WAIT_S if port_limit_s is None else max(0, min(PORT_WAIT_S, port_limit_s))
            self.port_wait_s = wait_port_free(host, int(port), limit)
            if self.port_wait_s is None:
                self.rc = "relay port %s:%s still taken after %.0f s" % (host, port, limit)
                self.log.write("%s: not started\n" % self.rc)
                self.log.close()
                self.t0 = self.t1 = time.time()
                return self
        self.t0 = time.time()
        self.proc = subprocess.Popen(self.cmd, stdout=self.log, stderr=subprocess.STDOUT, env=self.env,
                                     cwd=self.work_dir, start_new_session=True)
        return self

    def poll(self):
        if self.proc is not None and self.rc is None:
            rc = self.proc.poll()
            if rc is not None:
                self.rc, self.t1 = rc, time.time()
                self.log.close()
        return self.rc

    def stop(self, grace_s=30, proc="/proc"):
        """SIGTERM, then SIGKILL, to the launch's process group and to every group its descendants started (torchx
        starts each task in a new session, and nemo_run does not set torchx's SIGTERM handler that would close
        it), never to our own group. The descendants are listed before the first signal (after it,
        an orphan no longer has the launch as parent); what is still alive at the end is kept in left_alive."""
        if self.proc is None or self.poll() is not None:
            return
        listed = [self.proc.pid] + [p for p, _ in descendants(self.proc.pid, read_proc_table(proc))]
        groups = set()
        for pid in listed:
            try:
                groups.add(os.getpgid(pid))
            except ProcessLookupError:
                pass
        groups.discard(os.getpgid(0))
        self.groups = sorted(groups)
        for sig, wait in ((signal.SIGTERM, grace_s), (signal.SIGKILL, 10)):
            for g in self.groups:
                try:
                    os.killpg(g, sig)
                except (ProcessLookupError, PermissionError):
                    pass
            try:
                self.proc.wait(timeout=wait)
            except subprocess.TimeoutExpired:
                continue
            break
        for g in self.groups:  # what is left in the other groups (a task of torchx that outlived the launch)
            try:
                os.killpg(g, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass
        t_end = time.time() + 5
        while time.time() < t_end and any(_alive(p, proc) for p in listed[1:]):
            time.sleep(0.1)
        self.left_alive = [p for p in listed[1:] if _alive(p, proc)]
        if self.poll() is None:
            self.rc = "not stopped"
        elif self.rc not in (0,):
            self.rc = "stopped (%s)" % self.rc

    def prepare_done(self, proc="/proc"):
        """True once this launch's `ns prepare_data` has ended: its `ns eval` runs, or the launch itself ended."""
        if self.poll() is not None:
            return True
        return any(runs_ns_eval(argv) for _, argv in descendants(self.proc.pid, read_proc_table(proc)))


def wait_prepare_done(launch, timeout_s, sleep=time.sleep, clock=time.time):
    """Wait until the launch's data preparation has ended; False after timeout_s."""
    t0 = clock()
    while clock() - t0 < timeout_s:
        if launch.prepare_done():
            return True
        sleep(1.0)
    return launch.prepare_done()


# progress --------------------------------------------------------------------------------------------------------
TOKENS = re.compile(rb'"num_generated_tokens": (\d+)')


class Scanner:
    """Answers done and tokens of the finished answers in the output folders, read incrementally (only the bytes added
    since the last scan); a file that shrank or changed inode is read again from its start."""

    def __init__(self):
        self.files = {}

    def scan(self, root):
        totals = {}
        for p in _walk_files(root):
            name = os.path.basename(p)
            if not (name.startswith("output") and (name.endswith(".jsonl") or name.endswith(".jsonl-async"))):
                continue
            try:
                st = os.stat(p)
            except FileNotFoundError:
                continue
            f = self.files.get(p)
            if f is None or f["ino"] != st.st_ino or st.st_size < f["offset"]:
                f = self.files[p] = {"ino": st.st_ino, "offset": 0, "lines": 0, "tokens": 0, "rest": b""}
            with open(p, "rb") as fh:
                fh.seek(f["offset"])
                data = f["rest"] + fh.read()
                f["offset"] = fh.tell()
            cut = data.rfind(b"\n") + 1
            done, f["rest"] = data[:cut], data[cut:]
            f["lines"] += done.count(b"\n")
            f["tokens"] += sum(int(x) for x in TOKENS.findall(done))
        for p in list(self.files):
            if not os.path.exists(p):
                del self.files[p]
        for p, f in self.files.items():
            launch = os.path.relpath(p, root).split(os.sep)[0]
            t = totals.setdefault(launch, {"answers": 0, "tokens": 0})
            t["answers"] += f["lines"]
            t["tokens"] += f["tokens"]
        return totals


def open_connections(port, proc_net=("/proc/net/tcp", "/proc/net/tcp6")):
    """The established TCP connections to 127.0.0.1:<port> seen in /proc/net/tcp: {(local port, inode)}; None when
    unreadable (gVisor may not show them)."""
    want = ":%04X" % port
    found, readable = set(), False
    for path in proc_net:
        try:
            with open(path) as f:
                lines = f.read().splitlines()[1:]
        except OSError:
            continue
        readable = True
        for line in lines:
            parts = line.split()
            if len(parts) > 9 and parts[2].endswith(want) and parts[3] == "01":  # 01: ESTABLISHED
                found.add((parts[1].rsplit(":", 1)[-1], parts[9]))
    return found if readable else None


class OpenRequests:
    """Age of the oldest request still open to the server: every connection to the server's port
    is one request from the relay (it opens one per request: requests.request without a session); first seen at a
    sample, gone when closed."""

    def __init__(self, port):
        self.port, self.first_seen = port, {}

    def sample(self, now=None):
        now = time.time() if now is None else now
        conns = open_connections(self.port)
        if conns is None:
            return {"open": None, "oldest_s": None}
        for c in conns:
            self.first_seen.setdefault(c, now)
        for c in list(self.first_seen):
            if c not in conns:
                del self.first_seen[c]
        oldest = min(self.first_seen.values()) if self.first_seen else None
        return {"open": len(conns), "oldest_s": round(now - oldest) if oldest is not None else 0}


def count_patterns(path, patterns):
    if not os.path.exists(path):
        return None
    regex = re.compile("|".join(re.escape(p) for p in patterns))
    with open(path, errors="replace") as f:
        return sum(1 for line in f if regex.search(line))


def rss_total_bytes(proc="/proc"):
    """Sum of the resident memory of every process, as /proc shows it. Shared pages (libraries, shared memory) count
    once per process that maps them, so the sum overstates the container's memory (104 GiB at stage 0, with
    32 GiB asked); the container's own count is meminfo_used_bytes. Modal's bill gives no peak either: the memory
    option is a request, not a limit (modal/app.py of Modal 1.6.3), billed as asked, or as used when that is higher."""
    total = 0
    for name in os.listdir(proc):
        if not name.isdigit():
            continue
        try:
            with open(os.path.join(proc, name, "status")) as f:
                for line in f:
                    if line.startswith("VmRSS:"):
                        total += int(line.split()[1]) * 1024
                        break
        except (OSError, ValueError):
            continue
    return total


def meminfo_used_bytes(path="/proc/meminfo"):
    """MemTotal minus MemAvailable in /proc/meminfo, in bytes: the container's memory as its kernel counts it (under
    Modal, gVisor's own count, where MemAvailable is MemFree: the file cache and the mapped files count as used, while
    Linux counts most of its file cache as available), a page shared by several processes counted once; None when a
    field or the file is missing."""
    fields = {}
    try:
        with open(path) as f:
            for line in f:
                key, _, rest = line.partition(":")
                if key in ("MemTotal", "MemAvailable"):
                    fields[key] = int(rest.split()[0]) * 1024
    except (OSError, ValueError, IndexError):
        return None
    if len(fields) != 2:
        return None
    return fields["MemTotal"] - fields["MemAvailable"]


# the server --------------------------------------------------------------------------------------------------------
NON_DEFAULT = re.compile(r"non-default args: (\{.*\})\s*$")
KV_BLOCKS = re.compile(r"Extended KV cache to ([0-9]+) blocks")
KV_TOKENS = re.compile(r"GPU KV cache size: ([0-9,]+) tokens")


def server_start_lines(log_text):
    """The server's start lines kept: its non-default args (parsed), the KV cache pages."""
    import ast
    out = {"non_default_args": None, "kv_cache_blocks": None, "kv_cache_tokens": None}
    for line in log_text.splitlines():
        m = NON_DEFAULT.search(line)
        if m:
            try:
                out["non_default_args"] = ast.literal_eval(m.group(1))
            except (ValueError, SyntaxError):
                out["non_default_args"] = "unreadable"
        m = KV_BLOCKS.search(line)
        if m:
            out["kv_cache_blocks"] = int(m.group(1))
        m = KV_TOKENS.search(line)
        if m:
            out["kv_cache_tokens"] = int(m.group(1).replace(",", ""))
    return out


def args_differences(found, expected):
    """The server options that differ from the expected ones: missing or other values, and options not expected."""
    if not isinstance(found, dict):
        return ["non-default args line missing or unreadable"]
    out = ["%s: %r, not %r" % (k, found.get(k), v) for k, v in expected.items() if found.get(k) != v]
    out += ["%s: %r, not expected" % (k, found[k]) for k in found if k not in expected]
    return out


def find_pattern_files(roots, pattern, suffixes=(".ptx", ".llir", ".ttgir", ".ttir"), max_bytes=64 << 20):
    """Files under roots (triton's caches) whose name ends with one of suffixes and that hold pattern."""
    pat = pattern.encode()
    hits = []
    for root in roots:
        if not root or not os.path.isdir(root):
            continue
        for d, _, names in os.walk(root):
            for n in names:
                if not n.endswith(suffixes):
                    continue
                p = os.path.join(d, n)
                try:
                    if os.path.getsize(p) <= max_bytes:
                        with open(p, "rb") as f:
                            if pat in f.read():
                                hits.append(p)
                except OSError:
                    continue
    return sorted(set(hits))


SAMPLE = re.compile(r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{([^}]*)\})?\s+(\S+)")
LABEL = re.compile(r'(\w+)="((?:[^"\\]|\\.)*)"')


def metric_total(text, name, **labels):
    """Sum of the samples of `name` whose labels include `labels` in a /metrics text (nixl_probe.py's _total); None
    when there is none."""
    found = None
    for line in text.splitlines():
        m = SAMPLE.match(line)
        if m and m.group(1) == name:
            got = dict(LABEL.findall(m.group(2) or ""))
            if all(got.get(k) == v for k, v in labels.items()):
                found = (found or 0.0) + float(m.group(3))
    return found
