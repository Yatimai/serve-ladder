"""serve-ladder step3_tail: the step-3 investigation of the 1% slowest requests.
It runs step 2's server and traffic through step 2's launcher, which it imports (step2_cost/modal_cost.py, with
bench/modal_bench.py, step2_cost/search.py, step1_quality/kernels.py and step1_quality/nemo_eval_core.py): the same loop
of blocks (modal_cost.run: one container per run_id, a failed block run again once, the later blocks of a setup that
broke twice skipped, state.json), the same block kinds (search, margin, exit, fixed), the same servers, router
(vllm-router 0.1.17, power_of_two), client and hybrid traffic (the Azure trace's times and lengths, the prompts of the
text sets, set k at level k of a server start), the same checks, and the same GPU sampler (nvidia-smi every
gpu_clocks_ms into gpu_clocks.csv, started and stopped by modal_cost.Block). A block here is a TailBlock, a
modal_cost.Block with four additions:
  1. the step recorder, per setup ("tail": "on" or "off"): with "on", vLLM loads the two plugins of tail_plugins/
     (VLLM_PLUGINS names them; SERVE_LADDER_TAIL_DIR is the block's folder, where they write steps_*.jsonl and
     finished_*.jsonl), and the setup's model entry points to a format whose options add --enable-per-request-metrics;
     with "off", VLLM_PLUGINS is set to an empty name, so vLLM loads no plugin: ours are never imported, nor vLLM's
     two LoRA resolver plugins, which do nothing without VLLM_LORA_RESOLVER_CACHE_DIR or VLLM_LORA_RESOLVER_HF_REPO_LIST
     (their code, vLLM 0.34.0), unset here as in step 2;
  2. every client run gets --request-id-prefix "<level name>-", so the requests of a level are named
     <level name>-<rank of the trace line>, the name the plugins and the server see;
  3. the start checks of step 2 (modal_cost.Block._start_checks, which refuses any server option not in the settings'
     expected_non_default_args) expect step 3's options too: enable_per_request_metrics on a copy with the plugins
     only; and, in a block under nsys only, the profiler's configuration: vLLM 0.34.0 reads --profiler-config into a
     ProfilerConfig object (vllm/engine/arg_utils.py:368-375) and prints that object in its "non-default args" line
     (vllm/entrypoints/common/startup.py:96) as 'profiler_config': ProfilerConfig(...), which step 1's reader of the
     line (a Python literal) cannot parse: the block takes that entry out of each copy's line before step 2's checks
     read it, and checks it on its own, each field the format's --profiler-config sets (profiler, max_iterations)
     with the value set there;
  4. "nsys" (block): the copy on GPU 0 runs under nsys (the wrapper bin/vllm, first in PATH, starts nsys only for that
     copy and only when SERVE_LADDER_NSYS_OUT is set), with --trace=cuda-sw (the hardware trace of B200 drops kernels),
     the nodes of CUDA graphs, NVTX, and a capture range opened by vLLM's "cuda" profiler, whose stop does not itself
     flush the CUDA trace buffers (--flush-on-cudaprofilerstop=false; nsys flushes them when the collection ends):
     start_after_s seconds into the block's first level that is not a warm-up, the block posts /start_profile to that
     copy, which profiles the number of steps set by max_iterations in the format's --profiler-config (a window of N
     steps), then stops by itself;
     when the block stops, that copy gets SIGTERM first and up to stop_wait_s (at most the container's time left less
     300 s) to let nsys write its report; the time it took and the report's size go to summary.json. nsys puts the
     traced server in a process group of its own, so a block under nsys must be the schedule's last
     (check_tail_settings); if that server outlived its wait, a second attempt of the block would find GPU 0 busy and
     fail too.
check_image prints what image_check() reads, on a processor only: the image's tool versions and vLLM's plugin entry
points.
Files: as step 2 (runs/<run_id>/ on the volume serve-ladder-results, one folder per block, gpu_clocks.csv included),
plus in each block folder the plugins' files (copied to the volume after each level, and whole at the block's end), and
nsys_copy0.nsys-rep when asked (at the block's end); summary.json holds "tail" (md5 of this file, of the plugins and of
the wrapper, tool versions, the GPU driver's version, environment of the servers, nsys timings) and, for each copy of
a block under nsys, the profiler's configuration its start checks read.
Usage (client modal 1.6.3, from this folder):
  modal run modal_tail.py::check_image
  modal run --detach modal_tail.py::main --settings <settings file>
      --run-id <step3_dry_run or step3_measure>_<yyyymmdd>_<n> --freeze <freeze file>
The freeze file is a text file with one table, a row `| <path> | <md5> |` per frozen file, the paths counted from the
folder that holds this project's folder. Before it hands a run over, main() refuses to launch (prepare()) when
a file of that table is missing or has another md5, when the table lacks a file the container runs (FROZEN) or the
settings file given, when the run's name is not the settings' name (with _ for -) followed by _<yyyymmdd>_<n>, or
when check_tail_settings refuses the settings. Otherwise it hands the run over to Modal by .spawn() and returns at
once: the run goes on without the PC, which may be turned off once the run's first files are on the volume (the proof
that the container started). `modal run` has by then created the app, with its image and its functions, from the
files on the disk: a refused launch leaves an app with no run.
The time limit: main() gives each run its own, the settings' timeout_s, through with_options, and modal_cost.run,
which counts its time from timeout_s, starts no block it has no time left for and keeps 300 s to stop and save. Should
with_options have no effect, run()'s decorator carries Modal's last resort, TIME_LIMIT_S (3 hours): the longest
timeout_s of the settings, the measure's 10,078 s, and 12 minutes more for a run that ends late. Modal counts the
container's start apart (client modal 1.6.3, modal/app.py:868-869: one limit for the inputs, one for the startup).
(two local entry points: Modal 1.6.3 refuses `modal run modal_tail.py` without the name of one)
"""
import ast
import glob
import hashlib
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
import urllib.request

import modal

HERE = os.path.dirname(os.path.abspath(__file__))
for sub in ("step2_cost", "bench", "step1_quality"):
    sys.path.insert(0, os.path.join(HERE, "..", sub))
import modal_bench as bench  # noqa: E402
import modal_cost as mc  # noqa: E402

APP = modal.App("serve-ladder-tail")
MODELS = modal.Volume.from_name("serve-ladder-models", create_if_missing=True)
RESULTS = modal.Volume.from_name("serve-ladder-results", create_if_missing=True)
NSYS_PKG = "nsight-systems-2026.1.3"  # the CUDA repository of the image's Ubuntu 24.04
TIME_LIMIT_S = 10800  # Modal's last resort for a container: the longest timeout_s of the settings, and 12 minutes more
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))  # holds the project's folder: the freeze file's paths start here
PROJECT = os.path.basename(os.path.dirname(HERE))
FROZEN_ROW = re.compile(r"^\| (\S+) \| ([0-9a-f]{32}) \|$", re.M)  # a row of the freeze file's table
# what the container runs, which the freeze file must hold: this file, the plugins' folder, and the files of steps 0
# to 2 the image takes (bench.image holds hybrid_trace.py; the others are the Python sources added below)
FROZEN = ("step3_tail/modal_tail.py", "step3_tail/tail_plugins/bin/vllm", "step3_tail/tail_plugins/pyproject.toml",
          "step3_tail/tail_plugins/serve_ladder_tail/__init__.py",
          "step3_tail/tail_plugins/serve_ladder_tail/finished.py",
          "step3_tail/tail_plugins/serve_ladder_tail/steps.py", "step3_tail/tail_plugins/serve_ladder_tail/writer.py",
          "step2_cost/modal_cost.py", "step2_cost/search.py", "bench/modal_bench.py", "bench/hybrid_trace.py",
          "step1_quality/kernels.py", "step1_quality/nemo_eval_core.py")
PLUGINS_SRC = os.path.join(HERE, "tail_plugins")
PLUGINS_DST = "/opt/serve-ladder-tail"
WRAPPER_DIR = PLUGINS_DST + "/bin"
TAIL_ENV = ("VLLM_PLUGINS", "SERVE_LADDER_TAIL_DIR", "SERVE_LADDER_NSYS_OUT", "PATH")
PLUGIN_NAMES = "serve_ladder_steps,serve_ladder_finished"
PROFILER_KEY = "profiler_config"  # the entry of vLLM's options line that --profiler-config gives
OPTIONS_READ = "options_read"  # a folder in a block under nsys: the copies of the server logs its start checks read

image = (bench.image  # the image of steps 0 to 2: vLLM v0.34.0 by its digest, vllm-router 0.1.17, hybrid_trace.py
         .run_commands("apt-get update && apt-get install -y --no-install-recommends %s && rm -rf /var/lib/apt/lists/*"
                       % NSYS_PKG)
         .add_local_dir(PLUGINS_SRC, PLUGINS_DST, copy=True, ignore=["**/__pycache__", "**/*.egg-info", "build"])
         .run_commands("pip install --no-deps %s" % PLUGINS_DST, "chmod 755 %s/vllm" % WRAPPER_DIR)
         .add_local_python_source("modal_cost", "modal_bench", "search", "kernels", "nemo_eval_core"))


def _md5(path):
    try:
        with open(path, "rb") as f:
            return hashlib.md5(f.read()).hexdigest()
    except OSError:
        return None


def _out(cmd, timeout=60):
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return (r.stdout + r.stderr).strip()[-2000:]
    except Exception as e:  # noqa: BLE001
        return "error: %s" % str(e)[:300]


def tool_versions():
    """What the container holds: this file's and the plugins' md5, the versions of nsys, of vLLM and of the GPU driver
    (as nvidia-smi gives it for each GPU; "unknown" without a GPU), vLLM's plugin entry points."""
    plugins = {os.path.basename(p): _md5(p) for p in sorted(glob.glob(PLUGINS_DST + "/serve_ladder_tail/*.py"))}
    entry = _out([sys.executable, "-c", "from importlib.metadata import entry_points as e; import json; print(json.dumps("
                  "{g: sorted(x.name + '=' + x.value for x in e(group=g)) for g in ('vllm.general_plugins', "
                  "'vllm.stat_logger_plugins', 'vllm.platform_plugins', 'vllm.io_processor_plugins', "
                  "'vllm.endpoint_plugins')}))"])
    return {"modal_tail_md5": _md5(os.path.abspath(__file__)), "plugins_md5": plugins,
            "wrapper_md5": _md5(WRAPPER_DIR + "/vllm"), "nsys": _out(["nsys", "--version"]),
            "gpu_driver": mc._nvidia_smi("driver_version"),
            "vllm": _out([sys.executable, "-c", "import vllm; print(vllm.__version__)"]),
            "paths": _out(["sh", "-c", "command -v nsys vllm; ls -d /opt/nvidia/*/* 2>&1"]), "entry_points": entry}


def _cut_profiler(args_text):
    """One options line's dict, as vLLM printed it: (its text without the profiler_config entry, that entry's fields as
    a dict, or None without the entry); the other entries are kept as they are written, for step 1's reader. Raises
    ValueError (SyntaxError included) when the text is not a dict, or when its profiler_config entry is not one
    ProfilerConfig(<field>=<literal>, ...)."""
    tree = ast.parse(args_text, mode="eval").body
    if not isinstance(tree, ast.Dict) or any(k is None for k in tree.keys):
        raise ValueError("not a dict")
    kept, fields = [], None
    for k, v in zip(tree.keys, tree.values):
        if isinstance(k, ast.Constant) and k.value == PROFILER_KEY:
            if fields is not None or not (isinstance(v, ast.Call) and isinstance(v.func, ast.Name)
                                          and v.func.id == "ProfilerConfig" and not v.args
                                          and all(kw.arg for kw in v.keywords)):
                raise ValueError("a second or other profiler_config entry")
            fields = {kw.arg: ast.literal_eval(kw.value) for kw in v.keywords}
        else:
            kept.append("%s: %s" % (ast.get_source_segment(args_text, k), ast.get_source_segment(args_text, v)))
    return "{" + ", ".join(kept) + "}", fields


def profiler_entry_out(log_text):
    """(the log's text with the profiler_config entry taken out of each "non-default args" line, the fields of that
    entry in the last such line, the one step 1's reader keeps): the fields are None when that line has no such entry,
    "unreadable" when the line cannot be cut (it is then left as it is, and step 1's reader finds it unreadable too),
    and None without any such line."""
    lines, fields = log_text.split("\n"), None
    for n, line in enumerate(lines):
        m = mc.core.NON_DEFAULT.search(line)
        if m is None:
            continue
        try:
            text, fields = _cut_profiler(m.group(1))
        except (ValueError, SyntaxError):
            fields = "unreadable"
            continue
        lines[n] = line[:m.start(1)] + text + line[m.end(1):]
    return "\n".join(lines), fields


def profiler_wanted(fmt):
    """The fields the format's --profiler-config sets (its JSON value, the next option), or None without it."""
    if "--profiler-config" not in fmt or fmt.index("--profiler-config") + 1 >= len(fmt):
        return None
    try:
        want = json.loads(fmt[fmt.index("--profiler-config") + 1])
    except ValueError:
        return None
    return want if isinstance(want, dict) and want else None


def profiler_differences(fields, want):
    """Why a copy's profiler configuration is not the format's (an empty list when it is)."""
    if want is None:
        return ["the format sets no --profiler-config"]
    if fields is None:
        return ["profiler_config missing from the options line"]
    if not isinstance(fields, dict):
        return ["the options line cannot be read with its profiler_config entry"]
    return ["profiler_config %s: %r, not %r" % (k, fields.get(k), v) for k, v in sorted(want.items())
            if k not in fields or fields[k] != v]


class TailBlock(mc.Block):
    """A step-2 block with the step-3 additions (see the module's docstring)."""

    def _tail_env(self):
        env = {}
        if self.setup.get("tail") == "on":
            env["VLLM_PLUGINS"] = PLUGIN_NAMES
            env["SERVE_LADDER_TAIL_DIR"] = self.local
        else:
            env["VLLM_PLUGINS"] = ""
        if self.spec.get("nsys"):
            env["SERVE_LADDER_NSYS_OUT"] = os.path.join(self.local, "nsys_copy0")
            env["PATH"] = WRAPPER_DIR + ":" + os.environ.get("PATH", "")
        return env

    def start(self):
        env = self._tail_env()
        self.summary["tail"] = {"setup_tail": self.setup.get("tail", "off"), "server_env": env,
                                "nsys": self.spec.get("nsys"), "versions": tool_versions()}
        saved = {k: os.environ.get(k) for k in TAIL_ENV}
        for k in ("SERVE_LADDER_TAIL_DIR", "SERVE_LADDER_NSYS_OUT"):
            os.environ.pop(k, None)
        os.environ.update(env)
        try:
            super().start()  # the servers inherit os.environ as it is now
        finally:
            for k, v in saved.items():  # the client gets the environment back (the router and the GPU sampler,
                # started inside Block.start, have inherited these variables; they do not read them)
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v

    def _start_checks(self):
        """Step 2's start checks (Block._start_checks itself) on the options step 3 expects: step 2's, plus
        enable_per_request_metrics on a copy with the plugins; in a block under nsys, they read a copy of each server
        log with the profiler_config entry taken out of its options line, and that entry is checked on its own
        against the format's --profiler-config. Any failure stops the block."""
        s, local, nsys = self.s, self.local, bool(self.spec.get("nsys"))
        expected = dict(s["start_checks"]["expected_non_default_args"])
        if self.setup.get("tail") == "on":
            expected["enable_per_request_metrics"] = True
        profiler, read_dir = {}, None
        if nsys:
            read_dir = os.path.join(local, OPTIONS_READ)  # a sub-folder: Block.save copies only the folder's files
            os.makedirs(read_dir, exist_ok=True)
            for i in range(len(self.ports)):
                with open(os.path.join(local, "server_%d.log" % i), errors="replace") as f:
                    text, profiler[i] = profiler_entry_out(f.read())
                with open(os.path.join(read_dir, "server_%d.log" % i), "w", encoding="utf-8") as f:
                    f.write(text)
        failed = None
        try:
            self.s = dict(s, start_checks=dict(s["start_checks"], expected_non_default_args=expected))
            if read_dir:
                self.local = read_dir
            super()._start_checks()
        except mc.BlockFailed as e:
            failed = str(e)
        finally:
            self.s, self.local = s, local
        if nsys:
            want = profiler_wanted(s["formats"][self.model["format"]])
            failures = []
            for i in range(len(self.ports)):
                diffs = profiler_differences(profiler.get(i), want)
                entry = {"found": ({k: profiler[i].get(k) for k in sorted(want or {})}
                                   if isinstance(profiler.get(i), dict) else profiler.get(i)), "differences": diffs}
                checks = self.summary.get("start_checks") or []
                if i < len(checks):
                    checks[i]["profiler_config"] = entry
                    checks[i]["failures"] = checks[i].get("failures", []) + diffs
                failures += ["copy %d: %s" % (i, d) for d in diffs]
            if failures:
                failed = ((failed + " | ") if failed else "start checks failed: ") + " | ".join(failures)
        if failed:
            raise mc.BlockFailed(failed)

    def _client(self, cmd, log_name, timeout, seed):
        if log_name.startswith("client_") and log_name.endswith(".log"):
            cmd = cmd + ["--request-id-prefix", log_name[len("client_"):-len(".log")] + "-"]
        return super()._client(cmd, log_name, timeout, seed)

    def _start_profile(self):
        n = self.summary["tail"].setdefault("nsys_events", [])
        req = urllib.request.Request("http://127.0.0.1:%d/start_profile" % self.ports[0], data=b"", method="POST")
        t = time.time()
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                n.append({"start_profile_at": t, "status": r.status, "answered_after_s": round(time.time() - t, 3)})
        except Exception as e:  # noqa: BLE001
            n.append({"start_profile_at": t, "error": str(e)[:300]})

    def level(self, m, seconds=None, requests=None, max_concurrency=None, kind="fixed"):
        nsys = self.spec.get("nsys")
        timer = None
        if nsys and kind not in ("warmup", "fingerprint") and not self.summary["tail"].get("nsys_triggered"):
            self.summary["tail"]["nsys_triggered"] = True
            timer = threading.Timer(nsys["start_after_s"], self._start_profile)
            timer.daemon = True
            timer.start()
        try:
            return super().level(m, seconds=seconds, requests=requests, max_concurrency=max_concurrency, kind=kind)
        finally:
            if timer is not None:
                timer.cancel()  # a level shorter than start_after_s: no profile (the dry run sees it)
            self._save_tail_files()

    def _save_tail_files(self):
        """After each level, a copy of the plugins' files and of the clock samples as they are then (they are still
        being written; the block's end copies them whole), so a block cut by the container's time keeps them."""
        names = [n for n in os.listdir(self.local)
                 if n.startswith(("steps_", "finished_", "gpu_clocks", "plugin_errors"))]
        if names:
            self.save(names)

    def stop(self):
        nsys = self.spec.get("nsys")
        if nsys and self.procs:  # the traced copy first, with the time nsys needs to write its report
            first = self.procs[0]
            t0 = time.time()
            wait_s = max(10, min(nsys["stop_wait_s"], self.left(margin=300)))  # within the container's time left
            try:
                os.killpg(first.pid, signal.SIGTERM)
                first.wait(timeout=wait_s)
                waited = "exited"
            except subprocess.TimeoutExpired:
                waited = "still running after %d s: Block.stop kills nsys's group" % wait_s
            except ProcessLookupError:
                waited = "already gone"
            rep = os.path.join(self.local, "nsys_copy0.nsys-rep")
            self.summary["tail"]["nsys_stop"] = {"seconds": round(time.time() - t0, 1), "outcome": waited,
                                                 "wait_s": wait_s,
                                                 "report_bytes": os.path.getsize(rep) if os.path.exists(rep) else None}
        super().stop()  # step 2's: the GPU sampler, the servers' and the router's process groups, the logs


def _install_tail_blocks():
    """modal_cost.run builds its blocks with the name Block of its module, and saves to its RESULTS: both are pointed
    at this module's, the volume being the one this function mounts."""
    mc.Block = TailBlock
    mc.RESULTS = RESULTS
    mc.MODELS = MODELS


@APP.function(image=image, gpu="B200", cpu=16, memory=131072, timeout=TIME_LIMIT_S, single_use_containers=True,
              volumes={"/models": MODELS, "/results": RESULTS})
def run(s, run_id):
    _install_tail_blocks()
    return mc.run.local(s, run_id)


@APP.function(image=image, cpu=2, memory=4096, timeout=600)
def image_check():
    return tool_versions()


@APP.local_entrypoint()
def check_image():
    print(json.dumps(image_check.remote(), indent=1))


def check_tail_settings(s, run_id):
    """Refuse, before paying, step-3 settings that the checks below find unable to run as written (on top of
    modal_cost.check_settings)."""
    errors = mc.check_settings(s, run_id)
    for name, setup in s.get("setups", {}).items():
        if setup.get("tail", "off") not in ("on", "off"):
            errors.append("%s: tail must be on or off" % name)
        fmt = s.get("formats", {}).get(s.get("models", {}).get(setup.get("model"), {}).get("format"), [])
        if (setup.get("tail") == "on") != ("--enable-per-request-metrics" in fmt):
            errors.append("%s: the per-request metrics option goes with tail on, and only with it" % name)
    for k, b in enumerate(s.get("schedule", [])):
        setup = s.get("setups", {}).get(b.get("setup"))
        if setup is None or setup.get("model") not in s.get("models", {}):
            continue  # modal_cost.check_settings says why
        fmt = s.get("formats", {}).get(s["models"][setup["model"]].get("format"), [])
        n = b.get("nsys")
        if n is None:
            if "--profiler-config" in fmt:  # its start checks would refuse the profiler's entry of the options line
                errors.append("block %d: a format with --profiler-config goes with a block under nsys only" % k)
            continue
        if set(n) != {"start_after_s", "stop_wait_s"}:
            errors.append("block %d: nsys needs exactly start_after_s and stop_wait_s" % k)
        if profiler_wanted(fmt) is None:
            errors.append("block %d: nsys needs a format with --profiler-config (cuda, max_iterations)" % k)
        if setup["copies"] < 2:
            errors.append("block %d: nsys traces copy 0 of a two-copy setup" % k)
        if k != len(s["schedule"]) - 1:  # nsys gives the traced server its own process group: if nsys outlived
            # its wait, Block.stop would not kill that server, and a later block would find GPU 0 busy
            errors.append("block %d: a block under nsys must be the last of the schedule" % k)
    return errors


def frozen_files(freeze_path):
    """The rows of the freeze file's table, {path: md5}; SystemExit when the file has no such row, or a line that
    starts with a bar and is neither a row, nor the table's header, nor its rule (one table, every row read)."""
    with open(freeze_path, encoding="utf-8") as f:
        text = f.read()
    rows = FROZEN_ROW.findall(text)
    if not rows:
        raise SystemExit("refused: the freeze file has no table of files and md5")
    if len(rows) != sum(line.startswith("|") for line in text.splitlines()) - 2 or len(dict(rows)) != len(rows):
        raise SystemExit("refused: the freeze file's table has rows that cannot be read, or a file twice")
    return dict(rows)


def frozen_differences(frozen, settings_path, root):
    """Why the files on the disk are not the frozen ones (an empty list when they are): a file the container runs
    (FROZEN) or the settings file given is not in the table; a file of the table is missing or has another md5."""
    settings_rel = os.path.relpath(os.path.realpath(settings_path), os.path.realpath(root)).replace(os.sep, "/")
    bad = ["%s (not in the freeze file)" % name for name in [PROJECT + "/" + n for n in FROZEN] + [settings_rel]
           if name not in frozen]
    for name, md5 in sorted(frozen.items()):
        got = _md5(os.path.join(root, name))
        if got != md5:
            bad.append("%s (%s)" % (name, "missing" if got is None else "another md5"))
    return bad


def prepare(settings_path, run_id, freeze_path, root=None):
    """The settings, once the frozen files, the run's name and the settings have passed; SystemExit otherwise.
    It calls nothing at Modal."""
    bad = frozen_differences(frozen_files(freeze_path), settings_path, ROOT if root is None else root)
    if bad:
        raise SystemExit("refused: the files differ from the freeze file: %s" % ", ".join(bad))
    with open(settings_path) as f:
        s = json.load(f)
    name = str(s.get("name", "")).replace("-", "_")
    if not re.fullmatch(re.escape(name) + r"_\d{8}_[1-9]\d*", run_id or ""):
        raise SystemExit("refused: the run's name must be %s_<yyyymmdd>_<n>, not %s" % (name, run_id))
    errors = check_tail_settings(s, run_id)
    if errors:
        raise SystemExit("refused: " + "; ".join(errors))
    return s


@APP.local_entrypoint()
def main(settings: str, run_id: str, freeze: str):
    s = prepare(settings, run_id, freeze)
    call = run.with_options(gpu=s["gpu"], cpu=s["cpu"], memory=s["memory_mib"], timeout=s["timeout_s"]).spawn(s, run_id)
    print("handed over: run %s, call %s" % (run_id, call.object_id), flush=True)
