"""Tests of nemo_eval_core.py without Modal and without a GPU (the parts of modal_nemo_eval.py that the PC can run).
Cases: the relaunch guard (a second container under the same run name stops and touches only state.json; other
settings or another stage touch nothing); the GPUs counted (none at stage 0, one B200 after; nvidia-smi missing or
failing counts none); the settings checked before anything is paid; the tool's environment (NVIDIA's Env field plus
the allowed additions, nothing inherited); our settings files against the launcher's (make_nemo_configs.py check) and a
stage's copy (its differences listed); MMLU-Pro's second sample written from the drawn lines; the 5-minute copy (whole
files under a temporary name, the caches left out, a finished seed's -async deleted on the copy too); the resume (a
last line without its end of line removed, an empty folder required); one launch in its own process group and the
gate on its data preparation, with a fake tool whose `ns prepare_data` and `ns eval` are processes named ns; the
progress scanner; the server's start lines read on the real log of 20/11; triton's files with the
stochastic-rounding instruction; the counters read in a /metrics text. Also: nemo_run's home per launch and no GPU
for the tool; a seed that ends during a copy, and a finished file not yet whole on the copy; a folder put on the
volume whole; a finished file beside its -async dropped at the resume; a task started in a new session stopped with
its launch; the answers written and the requests sent again; the provenance of a frozen settings file.
The relay port (a port in TIME_WAIT counts as taken; a taken port given up at the limit,
or at the time left before the pass's deadline, and a freed one seen within a second; a launch whose port stays taken
not started, its exit code says why; a free port, no wait); the container's memory read in /proc/meminfo.
Usage: PYTHONDONTWRITEBYTECODE=1 python3 -I -B test_nemo_eval_parts.py <empty work folder>   (exit 0 if all hold)
"""
import copy
import hashlib
import json
import os
import signal
import subprocess
import sys
import textwrap
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import nemo_eval_core as core  # noqa: E402
import verdicts  # noqa: E402

START_LOG = os.path.join(HERE, "..", "data", "step1", "server_start_lines_20261120.log")


def listing(d):
    out = {}
    for root, _, names in os.walk(d):
        for n in names:
            p = os.path.join(root, n)
            out[os.path.relpath(p, d)] = core.md5_file(p)
    return out


def main():
    work = sys.argv[1]
    if os.listdir(work):
        sys.exit("the work folder must be empty")
    with open(os.path.join(HERE, "nemo_eval_settings.json")) as f:
        s = json.load(f)
    checks = []

    def check(name, ok, *details):
        checks.append((name, bool(ok), details))

    # the relaunch guard --------------------------------------------------------------------------------------------
    check("relaunched: no state, an empty list, one container", not core.relaunched({})
          and not core.relaunched({"containers": []}) and core.relaunched({"containers": [{"start": "x"}]}))
    vol = os.path.join(work, "vol", "runs", "m1-x")
    commits = []
    st1, state1 = core.begin_run(vol, s, "m1-x", "stage0", lambda: commits.append(1))
    with open(os.path.join(vol, "settings.json"), "w") as f:
        f.write("{}")
    with open(os.path.join(vol, "other_file.txt"), "w") as f:
        f.write("written by the first container\n")
    before = listing(vol)
    st2, state2 = core.begin_run(vol, s, "m1-x", "stage0", lambda: commits.append(2))
    after = listing(vol)
    changed = sorted(k for k in set(before) | set(after) if before.get(k) != after.get(k))
    check("first container: new, state.json written and committed at once", st1 == "new" and commits[0] == 1
          and len(state1["containers"]) == 1)
    check("second container, same name and settings: stopped as relaunched, only state.json touched",
          st2 == "relaunched" and changed == ["state.json"] and commits == [1, 2]
          and state2["containers"][-1]["stopped"].startswith("started again by Modal: stopped"), changed)
    s_other = copy.deepcopy(s)
    s_other["copy_every_s"] = 299
    before = listing(vol)
    st3, _ = core.begin_run(vol, s_other, "m1-x", "stage0", lambda: commits.append(3))
    st4, _ = core.begin_run(vol, s, "m1-x", "dry_run", lambda: commits.append(4))
    check("same name with other settings, or another stage: nothing touched, nothing committed",
          st3 == "other" and st4 == "other" and listing(vol) == before and commits == [1, 2])

    # the GPUs ------------------------------------------------------------------------------------------------------
    st0, dr = s["stages"]["stage0"], s["stages"]["dry_run"]
    check("stage 0: no GPU is right, a B200 is not", core.gpu_mismatch(st0, []) is None
          and core.gpu_mismatch(st0, ["NVIDIA B200"]) is not None)
    check("dry run: one B200 is right; none, an H100 or two B200 are not", core.gpu_mismatch(dr, ["NVIDIA B200"]) is None
          and core.gpu_mismatch(dr, []) and core.gpu_mismatch(dr, ["NVIDIA H100 80GB HBM3"])
          and core.gpu_mismatch(dr, ["NVIDIA B200", "NVIDIA B200"]))

    class R:
        def __init__(self, rc, out):
            self.returncode, self.stdout = rc, out

    def missing(*a, **k):
        raise FileNotFoundError("nvidia-smi")

    check("nvidia-smi missing, failing or hanging counts no GPU", core.gpus_from_nvidia_smi(missing) == []
          and core.gpus_from_nvidia_smi(lambda *a, **k: R(9, "NVIDIA B200\n")) == []
          and core.gpus_from_nvidia_smi(lambda *a, **k: (_ for _ in ()).throw(subprocess.TimeoutExpired("x", 1)))
          == [] and core.gpus_from_nvidia_smi(lambda *a, **k: R(0, "NVIDIA B200\n\n")) == ["NVIDIA B200"])

    # the settings ----------------------------------------------------------------------------------------------------
    check("the settings pass for the guard and stage 0", core.check_settings(s, "m1-stage0_20261128_1", "stage0", HERE)
          == [] and core.check_settings(s, "m1-stage0_20261128_1", "guard", HERE) == [])
    errs = core.check_settings(s, "m1-dry_20261128_1", "dry_run", HERE)
    check("the dry run is refused until stage 0's values are frozen", len(errs) == 4
          and all("not frozen yet" in e for e in errs), errs)
    errs_m = core.check_settings(s, "m1-measure_20261128_1", "measure", HERE)
    check("the measure is refused too until stage 0's values are frozen, before a B200 is rented (and the sentences)",
          sum("not frozen yet" in e for e in errs_m) == 4 and any("the sentences are not frozen" in e
                                                                  for e in errs_m), errs_m)
    s_f = copy.deepcopy(s)
    s_f["datasets"]["mmlu_pro"]["md5"] = {"a": "b"}
    for rel in s_f["datasets"]["prepared"]:
        s_f["datasets"]["prepared"][rel]["md5"] = "0" * 32
    check("frozen values: the dry run passes, the measure waits for the frozen sentences",
          core.check_settings(s_f, "m1-dry_20261128_1", "dry_run", HERE) == []
          and core.check_settings(s_f, "m1-measure_20261128_1", "measure", HERE)
          == ["the sentences are not frozen (phrases.frozen_by_author)"])
    s_g = copy.deepcopy(s)
    s_g["tool"]["launches"]["gpqa"]["md5"] = "0" * 32
    check("a config file that differs from its frozen md5 is refused",
          any("gpqa: config file" in e for e in core.check_settings(s_g, "m1-x", "stage0", HERE)))
    check("a bad run name and an unknown stage are refused", core.check_settings(s, "M1 x", "stage0", HERE)
          and core.check_settings(s, "m1-x", "stage9", HERE))

    # the tool's environment ----------------------------------------------------------------------------------------
    env = core.tool_env(s, "gpqa", "/root/m1/hf_home", "/root/m1/work/gpqa/relay_logs")
    nv = s["tool"]["nvidia_env"]
    check("the tool's environment: NVIDIA's Env field unchanged, the allowed additions, nothing else",
          all(env[k] == v for k, v in nv.items()) and core.env_differences(env, s) == []
          and set(env) == set(nv) | set(s["tool"]["env_added"]) | {s["tool"]["dummy_key_name"]}, sorted(env))
    check("its values: offline, telemetry off, the launch's own relay port, no token",
          env["HF_HUB_OFFLINE"] == "1" and env["HF_DATASETS_OFFLINE"] == "1"
          and env["NEMO_EVALUATOR_TELEMETRY_LEVEL"] == "0" and env["ADAPTER_PORT"] == "3826"
          and "HF_TOKEN" not in env and env["PATH"].startswith("/opt/venv/bin:")
          and not any(k in env for k in os.environ if k not in env and k in ("PWD", "PYTHONDONTWRITEBYTECODE")))
    ports = {core.tool_env(s, n, "x", "y")["ADAPTER_PORT"] for n in core.LAUNCHES}
    check("four launches, four relay ports", len(ports) == 4)
    envs = {n: core.tool_env(s, n, "x", "y") for n in core.LAUNCHES}
    homes = {e["NEMORUN_HOME"] for e in envs.values()}
    check("four launches, four nemo_run homes, outside the work folders copied to the volume, and the "
          "environment still NVIDIA's plus the allowed additions",
          len(homes) == 4 and all(not h.startswith(core.WORK_ROOT + "/") and not h.startswith(core.OUT_ROOT + "/")
                                  for h in homes)
          and all(core.env_differences(e, s) == [] for e in envs.values()), sorted(homes))
    check("no GPU for the tool, as in NVIDIA's container",
          all(e["CUDA_VISIBLE_DEVICES"] == "" for e in envs.values()))
    bad = dict(env, HF_TOKEN="x")
    bad["PATH"] = "/usr/bin"
    del bad["ADAPTER_PORT"]
    check("an added variable, a changed NVIDIA value and a missing addition are reported",
          core.env_differences(bad, s) == ["ADAPTER_PORT missing", "HF_TOKEN added, not allowed", "PATH changed"],
          core.env_differences(bad, s))

    # the settings files of the tool ----------------------------------------------------------------------------------
    cp = subprocess.run([sys.executable, "-I", "-B", os.path.join(HERE, "make_nemo_configs.py"), "check"],
                        capture_output=True, text=True, env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
    check("our four files are the launcher's with only the declared changes (make_nemo_configs.py check)",
          cp.returncode == 0 and cp.stdout.count("as declared") == 4, cp.stdout[-400:])
    out_cfg = os.path.join(work, "config_ef.yaml")
    diffs = core.stage_config(os.path.join(HERE, s["tool"]["launches"]["ifbench"]["config"]),
                              {"config.params.limit_samples": 5, "config.params.max_new_tokens": 16384}, out_cfg)
    import yaml
    with open(out_cfg) as f:
        written = yaml.safe_load(f)
    check("a stage's copy lists exactly its changes (the dry run's E2)", diffs == [
        ["config.params.limit_samples", "<absent>", 5], ["config.params.max_new_tokens", 131072, 16384]]
          and written["config"]["params"]["limit_samples"] == 5, diffs)
    check("config_differences sees a type change and a missing key", core.config_differences(
        {"a": 1, "b": {"c": 1}}, {"a": 1.0, "b": {}}) == [("a", 1, 1.0), ("b.c", 1, "<absent>")])

    # MMLU-Pro's second sample ----------------------------------------------------------------------------------------
    test = os.path.join(work, "test.jsonl")
    with open(test, "w") as f:
        for i in range(100):
            f.write(json.dumps({"problem": "q%d" % i, "expected_answer": "A"}) + "\n")
    idx = verdicts.draw_second_sample(100, 20, 20261127)
    md5, n = core.write_second_sample(test, idx, os.path.join(work, "seed1.jsonl"))
    with open(os.path.join(work, "seed1.jsonl")) as f:
        got = [json.loads(line)["problem"] for line in f]
    check("the second sample: the drawn lines, in the drawn order, bytes unchanged", n == 100
          and got == ["q%d" % i for i in idx] and md5 == core.md5_file(os.path.join(work, "seed1.jsonl")))
    with open(os.path.join(work, "cut.jsonl"), "w") as f:
        f.write('{"problem": "a"}\n{"problem": "b"')
    try:
        core.write_second_sample(os.path.join(work, "cut.jsonl"), [0], os.path.join(work, "x.jsonl"))
        check("a prepared file whose last line is cut is refused", False)
    except ValueError:
        check("a prepared file whose last line is cut is refused", True)

    # the 5-minute copy -------------------------------------------------------------------------------------------
    src, dst = os.path.join(work, "out"), os.path.join(work, "vol_out")
    eva = os.path.join(src, "eval-results", "gpqa")
    os.makedirs(os.path.join(src, "cache", "requests"))
    os.makedirs(os.path.join(src, "response_stats_cache"))
    os.makedirs(eva)
    with open(os.path.join(src, "cache", "requests", "cache.db"), "w") as f:
        f.write("sqlite")
    with open(os.path.join(src, "response_stats_cache", "s.db"), "w") as f:
        f.write("sqlite")
    with open(os.path.join(eva, "output-rs0.jsonl-async"), "w") as f:
        f.write('{"a": 1}\n{"a": 2')
    with open(os.path.join(eva, "half.part"), "w") as f:
        f.write("x")
    seen = {}
    copied, removed = core.copy_tree(src, dst, seen)
    check("copy: the outputs copied whole, the caches and the files being written left out",
          copied == ["eval-results/gpqa/output-rs0.jsonl-async"] and not os.path.exists(os.path.join(dst, "cache"))
          and not any(n.endswith(".part") for n in listing(dst)), copied)
    copied2, _ = core.copy_tree(src, dst, seen)
    check("copy again: an unchanged file is not copied again", copied2 == [])
    with open(os.path.join(eva, "output-rs0.jsonl"), "w") as f:
        f.write('{"a": 1}\n{"a": 2}\n')
    os.remove(os.path.join(eva, "output-rs0.jsonl-async"))
    copied3, removed3 = core.copy_tree(src, dst, seen)
    check("a finished seed: its output copied, its -async deleted on the copy too",
          copied3 == ["eval-results/gpqa/output-rs0.jsonl"] and removed3 == ["eval-results/gpqa/output-rs0.jsonl-async"]
          and sorted(listing(dst)) == ["eval-results/gpqa/output-rs0.jsonl"])
    # a seed that ends during a copy, its folder listed before (a listing taken while only its -async
    # existed, as os.walk lists a folder when it enters it)
    src9, dst9 = os.path.join(work, "out9"), os.path.join(work, "vol9")
    d9 = os.path.join(src9, "eval-results", "gpqa")
    os.makedirs(d9)
    with open(os.path.join(d9, "output-rs1.jsonl-async"), "w") as f:
        f.write('{"a": 1}\n')
    seen9 = {}
    core.copy_tree(src9, dst9, seen9)
    stale = list(core._walk_files(src9))
    with open(os.path.join(d9, "output-rs1.jsonl"), "w") as f:  # the seed ends: its finished file, then no -async
        f.write('{"a": 1}\n')
    os.remove(os.path.join(d9, "output-rs1.jsonl-async"))
    real_walk, calls = core._walk_files, []

    def walk_stale_once(root, exclude=core.EXCLUDED_DIRS):
        calls.append(root)
        return iter(stale) if len(calls) == 1 else real_walk(root, exclude)

    core._walk_files = walk_stale_once
    try:
        copied9, removed9 = core.copy_tree(src9, dst9, seen9)
    finally:
        core._walk_files = real_walk
    check("a seed that ends during the copy keeps its -async on the copy until its finished file is there",
          copied9 == [] and removed9 == []
          and sorted(listing(dst9)) == ["eval-results/gpqa/output-rs1.jsonl-async"], copied9, removed9)
    copied9b, removed9b = core.copy_tree(src9, dst9, seen9)
    check("the next copy brings the finished file, then deletes the -async",
          copied9b == ["eval-results/gpqa/output-rs1.jsonl"]
          and removed9b == ["eval-results/gpqa/output-rs1.jsonl-async"]
          and sorted(listing(dst9)) == ["eval-results/gpqa/output-rs1.jsonl"], copied9b, removed9b)
    with open(os.path.join(d9, "output-rs2.jsonl"), "w") as f:  # a finished file on the copy, but not whole
        f.write('{"a": 1}\n{"a": 2}\n')
    os.makedirs(os.path.join(dst9, "eval-results", "gpqa"), exist_ok=True)
    with open(os.path.join(dst9, "eval-results", "gpqa", "output-rs2.jsonl"), "w") as f:
        f.write('{"a": 1}\n')
    with open(os.path.join(dst9, "eval-results", "gpqa", "output-rs2.jsonl-async"), "w") as f:
        f.write('{"a": 1}\n{"a": 2}\n')
    core._walk_files = lambda root, exclude=core.EXCLUDED_DIRS: iter([]) if root == src9 else real_walk(root, exclude)
    try:
        _, removed9c = core.copy_tree(src9, dst9, {})
    finally:
        core._walk_files = real_walk
    check("a finished file of another size on the copy keeps the -async there",
          removed9c == [] and os.path.exists(os.path.join(dst9, "eval-results", "gpqa", "output-rs2.jsonl-async")),
          removed9c)
    # a folder put on the volume under a temporary name, then renamed; a leftover of a cut copy removed
    fsrc = os.path.join(work, "folder_src", "sub")
    os.makedirs(fsrc)
    with open(os.path.join(fsrc, "x.arrow"), "w") as f:
        f.write("data")
    fdst = os.path.join(work, "vol_folder", "datasets", "TIGER-Lab___mmlu-pro")
    os.makedirs(fdst + ".part")
    with open(os.path.join(fdst + ".part", "half"), "w") as f:
        f.write("a cut copy")
    core.put_folder(os.path.join(work, "folder_src"), fdst)
    check("the folder put whole under its name, the leftover of a cut copy gone",
          listing(fdst) == {"sub/x.arrow": hashlib.md5(b"data").hexdigest()} and not os.path.exists(fdst + ".part"),
          listing(fdst))
    with open(os.path.join(fsrc, "y.arrow"), "w") as f:
        f.write("more data")
    fdst2 = os.path.join(work, "vol_folder", "datasets", "second")
    real_copytree = core.shutil.copytree

    def copytree_cut(src_d, dst_d, *a, **kw):  # the container stops after the first file
        os.makedirs(os.path.join(dst_d, "sub"))
        first = sorted(os.listdir(os.path.join(src_d, "sub")))[0]
        core.shutil.copyfile(os.path.join(src_d, "sub", first), os.path.join(dst_d, "sub", first))
        raise OSError("the copy is cut here")

    core.shutil.copytree = copytree_cut
    try:
        core.put_folder(os.path.join(work, "folder_src"), fdst2)
        cut_raised = False
    except OSError:
        cut_raised = True
    finally:
        core.shutil.copytree = real_copytree
    check("a copy cut in its middle leaves only the temporary name, never a folder that looks complete",
          cut_raised and not os.path.exists(fdst2) and os.path.isdir(fdst2 + ".part"), cut_raised)

    # the resume ----------------------------------------------------------------------------------------------------
    p = os.path.join(work, "a.jsonl-async")
    with open(p, "wb") as f:
        f.write(b'{"x": 1}\n{"x": 2}\n{"x": 3')
    removed_bytes = core.drop_unterminated_last_line(p)
    with open(p, "rb") as f:
        check("a last line without its end of line is removed", removed_bytes == 7 and f.read() == b'{"x": 1}\n{"x": 2}\n')
    check("a file ending with its end of line is left as it is", core.drop_unterminated_last_line(p) == 0)
    cut_src = os.path.join(work, "cut_copy")
    os.makedirs(os.path.join(cut_src, "eval-results", "mmlu-pro"))
    os.makedirs(os.path.join(cut_src, "cache"))
    with open(os.path.join(cut_src, "cache", "c.db"), "w") as f:
        f.write("x")
    with open(os.path.join(cut_src, "eval-results", "mmlu-pro", "output.jsonl-async"), "w") as f:
        f.write('{"q": 1, "_async_position": 0}\n{"q": 2, "_async_p')
    target = os.path.join(work, "restored")
    rec = core.restore_outputs(cut_src, target)
    with open(os.path.join(target, "eval-results", "mmlu-pro", "output.jsonl-async")) as f:
        lines = f.read().splitlines()
    check("restore: the files put back, the cut line removed, the caches not restored, md5 recorded",
          lines == ['{"q": 1, "_async_position": 0}'] and not os.path.exists(os.path.join(target, "cache"))
          and rec["eval-results/mmlu-pro/output.jsonl-async"]["bytes_removed"] > 0
          and "md5_after" in rec["eval-results/mmlu-pro/output.jsonl-async"], rec)
    try:
        core.restore_outputs(cut_src, target)
        check("restore refuses a folder that is not empty", False)
    except ValueError:
        check("restore refuses a folder that is not empty", True)
    both_src = os.path.join(work, "both_copy", "eval-results", "gpqa")
    os.makedirs(both_src)
    with open(os.path.join(both_src, "output-rs0.jsonl"), "w") as f:  # caught while the tool wrote it
        f.write('{"q": 1}\n')
    with open(os.path.join(both_src, "output-rs0.jsonl-async"), "w") as f:
        f.write('{"q": 1, "_async_position": 0}\n{"q": 2, "_async_position": 1}\n')
    with open(os.path.join(both_src, "output-rs1.jsonl"), "w") as f:  # a finished seed alone: kept
        f.write('{"q": 1}\n{"q": 2}\n')
    target_b = os.path.join(work, "restored_both")
    rec_b = core.restore_outputs(os.path.join(work, "both_copy"), target_b)
    check("a finished file beside its -async is dropped (the tool writes it again), a finished seed kept",
          sorted(listing(target_b)) == ["eval-results/gpqa/output-rs0.jsonl-async", "eval-results/gpqa/output-rs1.jsonl"]
          and rec_b["eval-results/gpqa/output-rs0.jsonl"].get("dropped_unsure_finished") is True
          and "dropped_unsure_finished" not in rec_b["eval-results/gpqa/output-rs1.jsonl"], rec_b)

    # one launch and the gate on its data preparation -------------------------------------------------------------
    tooldir = os.path.join(work, "faketool")
    os.makedirs(tooldir)
    ns = os.path.join(tooldir, "ns")
    with open(ns, "w") as f:
        f.write(textwrap.dedent("""\
            import sys, time
            time.sleep({"prepare_data": 2.0, "eval": 3.0}[sys.argv[1]])
            """))
    evaluator = os.path.join(tooldir, "nemo_evaluator_fake.py")
    with open(evaluator, "w") as f:
        f.write(textwrap.dedent("""\
            import subprocess, sys
            py, ns = sys.argv[1], sys.argv[2]
            sys.exit(subprocess.call(["bash", "-c", "%s %s prepare_data mmlu-pro && %s %s eval --x" % (py, ns, py, ns)]))
            """))
    launch = core.Launch("mmlu_pro_seed1", [sys.executable, "-I", "-B", evaluator, sys.executable, ns],
                         dict(os.environ, PYTHONDONTWRITEBYTECODE="1"), os.path.join(work, "launch_work"))
    t0 = time.time()
    launch.start()
    time.sleep(0.8)
    early = launch.prepare_done()
    gate = core.wait_prepare_done(launch, 30)
    t_gate = time.time() - t0
    check("the gate waits while `ns prepare_data` runs, opens once `ns eval` runs", not early and gate
          and 2.0 <= t_gate < 4.5, early, round(t_gate, 2))
    pids = [p for p, _ in core.descendants(launch.proc.pid, core.read_proc_table())] + [launch.proc.pid]
    launch.stop(grace_s=5)
    time.sleep(0.5)
    alive = [p for p in pids if os.path.exists("/proc/%d" % p)
             and open("/proc/%d/stat" % p).read().split()[2] != "Z"]
    check("stop: SIGTERM then SIGKILL to the whole group, no process left", launch.rc not in (None, 0, "not stopped")
          and not alive, launch.rc, alive)
    with open(os.path.join(work, "launch_work", "tool.log")) as f:
        check("the launch's log starts with its command", f.readline().startswith("$ "))
    quick = core.Launch("x", [sys.executable, "-c", "import sys; sys.exit(3)"], dict(os.environ),
                        os.path.join(work, "launch_quick"))
    quick.start()
    check("a launch that ends before `ns eval` opens the gate (its exit code then tells)",
          core.wait_prepare_done(quick, 10) and quick.rc == 3)
    # a task started in a new session (as torchx starts each one), and deaf to SIGTERM, is stopped with the
    # launch (its group reached, then SIGKILL to what is left)
    gc_pid_file = os.path.join(work, "grandchild.pid")
    parent = os.path.join(tooldir, "parent_with_new_session_child.py")
    with open(parent, "w") as f:
        f.write(textwrap.dedent("""\
            import subprocess, sys, time
            deaf = ("import os, signal, sys, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); "
                    "open(sys.argv[1] + '.part', 'w').write(str(os.getpid())); "
                    "os.replace(sys.argv[1] + '.part', sys.argv[1]); time.sleep(120)")
            subprocess.Popen([sys.executable, "-c", deaf, sys.argv[1]], start_new_session=True)
            time.sleep(120)
            """))
    torchx_like = core.Launch("gpqa", [sys.executable, "-I", "-B", parent, gc_pid_file],
                              dict(os.environ, PYTHONDONTWRITEBYTECODE="1"), os.path.join(work, "launch_session"))
    torchx_like.start()
    for _ in range(100):
        if os.path.exists(gc_pid_file):
            break
        time.sleep(0.1)
    gc_pid = int(open(gc_pid_file).read())
    gc_group, launch_group = os.getpgid(gc_pid), os.getpgid(torchx_like.proc.pid)
    torchx_like.stop(grace_s=5)
    gc_alive = core._alive(gc_pid)
    if gc_alive:  # a failed case: the test's own grandchild, killed by its number
        os.kill(gc_pid, signal.SIGKILL)
    check("stop reaches the group a descendant started (a new session), never ours; nothing left alive",
          gc_group != launch_group and gc_group in torchx_like.groups and launch_group in torchx_like.groups
          and os.getpgid(0) not in torchx_like.groups and not gc_alive
          and torchx_like.left_alive == [], gc_group, torchx_like.groups, torchx_like.left_alive)
    # our own group is never signalled: a launch whose process is in the test's group, the signals recorded only
    # (none is sent), the process ended by its number
    ours = core.Launch("ours", [], {}, os.path.join(work, "launch_ours"))
    ours.proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    ours.log = open(os.path.join(work, "launch_ours.log"), "w")
    sent, real_killpg = [], core.os.killpg
    killer = __import__("threading").Timer(0.5, lambda: os.kill(ours.proc.pid, signal.SIGKILL))
    core.os.killpg = lambda g, sig: sent.append((g, sig))
    killer.start()
    try:
        ours.stop(grace_s=5)
    finally:
        core.os.killpg = real_killpg
        killer.cancel()
    check("a group that is ours is left out of the signals", os.getpgid(0) not in ours.groups
          and all(g != os.getpgid(0) for g, _ in sent), ours.groups, sent)

    # the relay port (stage 0 of 28/11: the relaunch in the same container found its port still in TIME_WAIT) -----
    socket, threading = __import__("socket"), __import__("threading")
    srv = socket.socket()
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)  # as werkzeug's server, the relay's
    srv.bind(("localhost", 0))
    srv.listen()
    tw_port = srv.getsockname()[1]
    cli = socket.create_connection(("localhost", tw_port))
    conn, _ = srv.accept()
    conn.close()  # the server side closes first: its port goes to TIME_WAIT
    time.sleep(0.2)
    cli.close()
    srv.close()
    time.sleep(0.2)
    check("the relay port: after the server side closed a connection first (TIME_WAIT), the port counts as taken, "
          "as for the tool's plain bind", not core.port_free("localhost", tw_port))
    held = socket.socket()
    held.bind(("localhost", 0))
    held.listen()
    h_port = held.getsockname()[1]
    t0 = time.time()
    taken = core.wait_port_free("localhost", h_port, 1.5)
    t_taken = time.time() - t0
    threading.Timer(1.2, held.close).start()
    freed = core.wait_port_free("localhost", h_port, 10)
    check("the relay port: a taken port is given up after the limit; a port freed is seen within a second",
          taken is None and 1.5 <= t_taken < 3.5 and freed is not None and 1.0 <= freed < 3.5,
          taken, round(t_taken, 2), freed)
    held2 = socket.socket()
    held2.bind(("localhost", 0))
    held2.listen()
    real_wait = core.PORT_WAIT_S
    core.PORT_WAIT_S = 1
    try:
        blocked = core.Launch("gpqa", [sys.executable, "-c", "pass"], {"ADAPTER_PORT": str(held2.getsockname()[1])},
                              os.path.join(work, "launch_port_taken")).start()
    finally:
        core.PORT_WAIT_S = real_wait
        held2.close()
    with open(os.path.join(work, "launch_port_taken", "tool.log")) as f:
        log_taken = f.read()
    check("a launch whose relay port stays taken: not started, its exit code says why (the pass sees a launch in "
          "error), its log starts with its command", blocked.proc is None and isinstance(blocked.rc, str)
          and "still taken" in blocked.rc and blocked.poll() == blocked.rc and blocked.prepare_done()
          and log_taken.startswith("$ ") and "not started" in log_taken, blocked.rc)
    probe = socket.socket()
    probe.bind(("localhost", 0))
    f_port = probe.getsockname()[1]
    probe.close()  # never listened nor connected: free at once
    free_launch = core.Launch("x", [sys.executable, "-c", "pass"], {"ADAPTER_PORT": str(f_port)},
                              os.path.join(work, "launch_port_free")).start()
    free_launch.proc.wait(timeout=30)
    check("a launch whose relay port is free starts at once (0 s waited) and runs",
          free_launch.port_wait_s == 0.0 and free_launch.poll() == 0, free_launch.port_wait_s, free_launch.rc)
    held3 = socket.socket()
    held3.bind(("localhost", 0))
    held3.listen()
    env3 = {"ADAPTER_PORT": str(held3.getsockname()[1])}
    try:
        t0 = time.time()
        late = core.Launch("gpqa", [sys.executable, "-c", "pass"], env3, os.path.join(work, "launch_port_late")).start(
            port_limit_s=-50)
        t_late = time.time() - t0
        t0 = time.time()
        short = core.Launch("gpqa", [sys.executable, "-c", "pass"], env3,
                            os.path.join(work, "launch_port_short")).start(port_limit_s=1.5)
        t_short = time.time() - t0
    finally:
        held3.close()
    check("a launch whose relay port stays taken waits no longer than the time left before the pass's deadline: not "
          "at all once it has passed, 1.5 s when that is shorter than PORT_WAIT_S", late.proc is None
          and "after 0 s" in late.rc and t_late < 1 and short.proc is None and "after 2 s" in short.rc
          and 1.5 <= t_short < 3.5, late.rc, round(t_late, 2), short.rc, round(t_short, 2))

    # the progress scanner ----------------------------------------------------------------------------------------
    out_root = os.path.join(work, "scan")
    d = os.path.join(out_root, "gpqa", "eval-results", "gpqa")
    os.makedirs(d)
    pa = os.path.join(d, "output-rs0.jsonl-async")
    with open(pa, "w") as f:
        f.write('{"num_generated_tokens": 10}\n{"num_generated_tokens": 20}\n{"num_gener')
    sc = core.Scanner()
    t1 = sc.scan(out_root)
    with open(pa, "a") as f:
        f.write('ated_tokens": 5}\n')
    t2 = sc.scan(out_root)
    with open(os.path.join(d, "output-rs0.jsonl"), "w") as f:
        f.write('{"num_generated_tokens": 10}\n{"num_generated_tokens": 20}\n{"num_generated_tokens": 5}\n')
    os.remove(pa)
    t3 = sc.scan(out_root)
    check("progress: finished lines and their tokens, read incrementally; a seed's final file counted once",
          t1 == {"gpqa": {"answers": 2, "tokens": 30}} and t2 == {"gpqa": {"answers": 3, "tokens": 35}}
          and t3 == {"gpqa": {"answers": 3, "tokens": 35}}, t1, t2, t3)
    log = os.path.join(work, "tool.log")
    with open(log, "w") as f:
        f.write("INFO Retrying request to /chat/completions in 0.5 seconds\nok\nWARNING x retrying 1/2\n")
    check("retries counted in a log", core.count_patterns(log, s["rule"]["retry_log_patterns"]) == 2)
    # the answers written per launch, and the requests sent again counted on the server's side
    ar = os.path.join(work, "answers")
    for rel, n_lines in (("gpqa/eval-results/gpqa/output-rs0.jsonl", 3), ("gpqa/eval-results/gpqa/output-rs1.jsonl", 2),
                         ("gpqa/eval-results/gpqa/output-rs1.jsonl-async", 3),  # both: the larger counts
                         ("gpqa/eval-results/gpqa/output-rs2.jsonl-async", 1), ("gpqa/eval-results/gpqa/metrics.json", 4),
                         ("gpqa/eval-results/gpqa/output-rs3.jsonl.done", 2),
                         ("gpqa/cache/requests/output.jsonl", 5), ("mmlu_pro/eval-results/mmlu-pro/output.jsonl", 6)):
        os.makedirs(os.path.dirname(os.path.join(ar, rel)), exist_ok=True)
        with open(os.path.join(ar, rel), "w") as f:
            f.write("{}\n" * n_lines)
    check("answers written: per seed its finished file or its -async, the larger when both; caches and other files "
          "left out", core.answer_lines(ar, ("gpqa", "mmlu_pro", "ifbench")) == {"gpqa": 7, "mmlu_pro": 6, "ifbench": 0},
          core.answer_lines(ar, ("gpqa", "mmlu_pro", "ifbench")))
    sa = core.requests_sent_again(100.0, 112.0, {"gpqa": 3, "ifbench": 0}, {"gpqa": 10, "ifbench": 4})
    check("requests sent again: finished by the server during the pass minus the answers written (12 - 11 = 1)",
          sa["sent_again"] == 1 and sa["finished_during"] == 12 and sa["answers_written"] == 11, sa)
    check("requests sent again: unknown when a counter could not be read",
          core.requests_sent_again(None, 112.0, {}, {})["sent_again"] is None
          and core.requests_sent_again(100.0, None, {}, {})["sent_again"] is None)

    # the server's start lines (from the real log of 20/11) --------------------------------------------------------------
    if os.path.exists(START_LOG):
        with open(START_LOG, errors="replace") as f:
            text = f.read()
        lines = core.server_start_lines(text)
        diff = core.args_differences(lines["non_default_args"], s["server"]["expected_non_default_args"])
        check("20/11's log: its non-default args parsed, its 5,902 KV pages read",
              isinstance(lines["non_default_args"], dict) and lines["non_default_args"]["port"] == 8001
              and lines["kv_cache_blocks"] == 5902 and lines["kv_cache_tokens"] == 3357582, lines["kv_cache_blocks"])
        check("20/11's options are not the expected ones: the differences are named (context, rounding, reasoning "
              "parser)",
              any(x.startswith("max_model_len") for x in diff) and any("philox" in x for x in diff)
              and any("reasoning_parser" in x for x in diff) and len(diff) == 5, diff)
        with open(START_LOG, errors="replace") as f:
            import kernels
            found = kernels.read(f)
        check("20/11's kernels: FLASHINFER_TRTLLM and FlashInferCuteDslNvFp4LinearKernel, no slow fallback",
              found["moe_backends"] and all(m == "FLASHINFER_TRTLLM" for m in found["moe_backends"])
              and "FlashInferCuteDslNvFp4LinearKernel" in found["nvfp4_gemm"] and found["slow_fallback"] is False)
    else:
        check("the lines of 20/11's server log are in data/step1", False, START_LOG)
    line = "(APIServer pid=1) INFO x [startup.py:96] non-default args: %r" % s["server"]["expected_non_default_args"]
    check("a line with exactly the expected options has no difference",
          core.args_differences(core.server_start_lines(line)["non_default_args"],
                                s["server"]["expected_non_default_args"]) == [])
    check("no options line is a difference", core.args_differences(None, {"a": 1}))
    extra = dict(s["server"]["expected_non_default_args"], gpu_memory_utilization=0.9)
    line_x = "(APIServer pid=1) INFO x [startup.py:96] non-default args: %r" % extra
    check("an option that is not expected is a difference (E1 stops on it)",
          core.args_differences(core.server_start_lines(line_x)["non_default_args"],
                                s["server"]["expected_non_default_args"])
          == ["gpu_memory_utilization: 0.9, not expected"])

    # triton's files and the counters -----------------------------------------------------------------------------
    tri = os.path.join(work, "triton", "abc")
    os.makedirs(tri)
    for name, text in (("k.ptx", "cvt.rs.f16x2.f32 %r1"), ("k2.ptx", "cvt.rn.f16.f32"), ("note.txt", "cvt.rs.f16x2.f32")):
        with open(os.path.join(tri, name), "w") as f:
            f.write(text)
    hits = core.find_pattern_files([os.path.join(work, "triton"), None, "/nonexistent"], s["server"]["cvt_rs_pattern"])
    check("triton's cache: only the kernel files holding cvt.rs.f16x2.f32", [os.path.basename(h) for h in hits]
          == ["k.ptx"], hits)
    metrics = ('# TYPE x counter\nvllm:request_success_total{engine="0",finished_reason="stop",model_name="super"} 7.0\n'
               'vllm:request_success_total{engine="0",finished_reason="length",model_name="super"} 2.0\n'
               'vllm:num_requests_running{engine="0",model_name="super"} 3.0\n')
    check("counters summed over their labels, or one label", core.metric_total(metrics, "vllm:request_success_total")
          == 9.0 and core.metric_total(metrics, "vllm:request_success_total", finished_reason="length") == 2.0
          and core.metric_total(metrics, "vllm:absent") is None)
    check("the processes' resident memory is read", core.rss_total_bytes() > 0)
    mi = os.path.join(work, "meminfo")
    with open(mi, "w") as f:
        f.write("MemTotal:       33554432 kB\nMemFree:         1000000 kB\nMemAvailable:   25165824 kB\n")
    with open(mi + "_short", "w") as f:
        f.write("MemTotal:       33554432 kB\n")
    check("the container's memory: MemTotal minus MemAvailable of /proc/meminfo (8 GiB here); None when a field or "
          "the file is missing; read on this machine", core.meminfo_used_bytes(mi) == 8 * 2 ** 30
          and core.meminfo_used_bytes(mi + "_short") is None and core.meminfo_used_bytes(mi + "_absent") is None
          and (core.meminfo_used_bytes() or 0) > 0, core.meminfo_used_bytes(mi), core.meminfo_used_bytes())

    # stage 0's values frozen into a new settings file (freeze_after_stage0.py)
    import freeze_after_stage0 as fz
    summary = {"stage": "stage0", "steps": {"ok": True, "datasets": {"mmlu_pro": {
        "md5": {"datasets/TIGER-Lab___mmlu-pro/default/0.0.0/b189/x.arrow": "a" * 32},
        "revisions": [s["datasets"]["mmlu_pro"]["revision"]]}},
        "prepare": {"prepared": {rel: {"lines": want["lines"], "md5": "%d" % i * 32}
                                 for i, (rel, want) in enumerate(s["datasets"]["prepared"].items())}}}}
    frozen, changed = fz.freeze(summary, s)
    check("stage 0's values frozen: the dry run's settings check then passes, the first file unchanged",
          core.check_settings(frozen, "m1-dry_20261128_1", "dry_run", HERE) == [] and len(changed) == 5
          and s["datasets"]["mmlu_pro"]["md5"] is None, changed)
    summary_path = os.path.join(work, "summary_stage0.json")
    with open(summary_path, "w") as f:
        json.dump(dict(summary, run_id="m1-stage0_20261128_1"), f)
    new_path = os.path.join(work, "settings_frozen.json")
    import contextlib
    import io
    with contextlib.redirect_stdout(io.StringIO()):
        fz.main([summary_path, os.path.join(HERE, "nemo_eval_settings.json"), new_path])
    with open(new_path) as f:
        written = json.load(f)
    check("the frozen file says where its values come from (stage 0's run, the md5 of the summary read)",
          written["frozen_from"] == {"stage0_run_id": "m1-stage0_20261128_1",
                                     "summary_md5": core.md5_file(summary_path)}
          and core.check_settings(written, "m1-dry_20261128_1", "dry_run", HERE) == [], written.get("frozen_from"))

    def refused(summ):
        try:
            fz.freeze(summ, s)
            return False
        except SystemExit:
            return True

    bad1 = copy.deepcopy(summary)
    bad1["steps"]["ok"] = False
    bad2 = copy.deepcopy(summary)
    bad2["steps"]["datasets"]["mmlu_pro"]["revisions"] = ["another", s["datasets"]["mmlu_pro"]["revision"]]
    bad3 = copy.deepcopy(summary)
    bad3["steps"]["prepare"]["prepared"]["gpqa/diamond.jsonl"]["lines"] = 197
    check("freezing refused after a stage 0 not ok, two revision folders, or a wrong line count",
          refused(bad1) and refused(bad2) and refused(bad3))

    nbad = 0
    for name, ok, details in checks:
        print("%-108s %s %s" % (name[:108], "ok" if ok else "FAILED", " ".join(str(x) for x in details)[:300]
                                if not ok else ""))
        nbad += not ok
    print("%d checks, %d failed" % (len(checks), nbad))
    sys.exit(1 if nbad else 0)


if __name__ == "__main__":
    main()
