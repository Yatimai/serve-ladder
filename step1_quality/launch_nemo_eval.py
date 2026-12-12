"""serve-ladder, step 1: the launcher of modal_nemo_eval.py, the same for stage 0, the dry run and the measure.

First its checks, without anything at Modal: the settings (nemo_eval_core.check_settings: the frozen config files,
the values stage 0 records, the sentences frozen before the measure), the files of the freeze, required at
every stage (its table "| path | md5 |", the paths from the folder that holds serve-ladder/:
the app's file, the launcher, the code and data files the image takes and the stage's settings file, each one
required in the table; a new freeze after freeze_after_stage0.py), and
the options of the stage against the ones frozen here (FROZEN:
stage 0 without a GPU, 8 processors, 32 GiB, 7,200 s; the dry run one B200, 16 processors, 128 GiB, 9,000 s; the
measure the same, 25,200 s): it prints the options it will pass and refuses to launch if one differs (the time limit
is the ceiling of the stage). Then `modal deploy modal_nemo_eval.py::APP` as it is; then
Function.from_name(app, "run").with_options(...).spawn(settings, run_id, stage): the call goes on at Modal whatever
happens to the PC; it prints the call's id and exits. Stage 0 has no gpu option at all (the function's decorator has
no GPU either: Modal 1.6.3 cannot remove by with_options a GPU written there).
At stage 0 only, before the stage itself, the relaunch guard is tried: the function called twice
under the run name <run_id>-guard, stage "guard" (the start checks only); the second call must answer "started again
by Modal: stopped" and touch no file but state.json, read back through the volume's API (free).
With --resume-from <run_id> (the measure only), the settings sent carry resume_from: the new run first puts back the
output folders of the cut run (a resume is a new run, under its own run name).
To stop a run: modal app stop <ap-...> --yes, the id read in `modal app list`.
Usage (a Python that has the modal client; nothing is sent to Modal with --check-only):
  PYTHONDONTWRITEBYTECODE=1 python -I -B launch_nemo_eval.py \\
      --settings nemo_eval_settings.json --stage stage0|dry_run|measure --run-id <id> --freeze <freeze.md> \\
      [--resume-from <id>] [--check-only]
"""
import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))  # holds serve-ladder/: a freeze's paths start there
sys.path.insert(0, HERE)
import nemo_eval_core as core  # noqa: E402

DEPLOY_REF = "modal_nemo_eval.py::APP"  # without "::APP", modal deploy looks for a variable named app
APP_NAME = "serve-ladder-step1"
RESULTS_VOLUME = "serve-ladder-results"
# the options frozen for each stage (the time limit is the stage's ceiling); the settings must hold the same
FROZEN = {"stage0": {"gpu": None, "cpu": 8, "memory_mib": 32768, "timeout_s": 7200},
          "dry_run": {"gpu": "B200", "cpu": 16, "memory_mib": 131072, "timeout_s": 9000},
          "measure": {"gpu": "B200", "cpu": 16, "memory_mib": 131072, "timeout_s": 25200}}
# what a freeze must list besides the stage's settings file: the app's file, the launcher, and what the image takes
# (modal_nemo_eval.py: add_local_file and add_local_python_source; the folders add_local_dir takes whole)
FREEZE_FILES = ("modal_nemo_eval.py", "launch_nemo_eval.py", "nemo_eval_core.py", "verdicts.py", "kernels.py",
             "fake_chat_server.py", "probe_s.py", "nvidia_tool_inventory.json")
FREEZE_DIRS = ("nemo_configs", "nvidia_launcher_0.2.6", "verifier_q116")


def frozen_differences(freeze_path, root=ROOT):
    """The files of a freeze's md5 table that are missing or differ: ["<no table>"]
    without a table row; ["<unread table rows>"] when a row is not of the form | path | md5 |."""
    with open(freeze_path, encoding="utf-8") as f:
        text = f.read()
    rows = re.findall(r"^\| (\S+) \| ([0-9a-f]{32}) \|$", text, re.M)
    if not rows:
        return ["<no table>"]
    if len(rows) != sum(line.startswith("|") for line in text.splitlines()) - 2:  # header and rule
        return ["<unread table rows>"]
    bad = []
    for name, md5 in rows:
        path = os.path.join(root, name)
        if not os.path.isfile(path):
            bad.append(name + " (missing)")
            continue
        with open(path, "rb") as f:
            if hashlib.md5(f.read()).hexdigest() != md5:
                bad.append(name)
    return bad


def freeze_required(settings_path, root=ROOT):
    """The paths, from root, that a freeze must list: the files and every file of the folders named above, the stage's
    settings file."""
    paths = [os.path.join(HERE, n) for n in FREEZE_FILES]
    for d in FREEZE_DIRS:
        for base, dirs, names in os.walk(os.path.join(HERE, d)):
            dirs.sort()
            paths += [os.path.join(base, n) for n in sorted(names)]
    return [os.path.relpath(p, root) for p in paths + [os.path.abspath(settings_path)]]


def freeze_missing(freeze_path, names):
    """The names a freeze's md5 table does not list (frozen_differences checks only the rows that are there)."""
    with open(freeze_path, encoding="utf-8") as f:
        listed = set(re.findall(r"^\| (\S+) \| [0-9a-f]{32} \|$", f.read(), re.M))
    return [n for n in names if n not in listed]


def stage_options(s, stage):
    """The options with_options receives: no gpu key at all without a GPU."""
    sp = s["stages"][stage]
    opts = {"cpu": sp["cpu"], "memory": sp["memory_mib"], "timeout": sp["timeout_s"]}
    if sp["gpu"] is not None:
        opts["gpu"] = sp["gpu"]
    return opts


def prepare(settings_path, stage, run_id, freeze_path=None, resume_from=None, root=ROOT, required=None):
    """The settings and the options, once every check has passed; SystemExit otherwise. Nothing at Modal. The freeze
    must list `required`, by default the paths of the function above."""
    if stage not in FROZEN:
        raise SystemExit("refused: stage must be one of %s" % ", ".join(FROZEN))
    if not freeze_path:
        raise SystemExit("refused: a freeze is required (--freeze)")
    bad = frozen_differences(freeze_path, root)
    if bad:
        raise SystemExit("refused: frozen files differ from the freeze: %s" % ", ".join(bad))
    missing = freeze_missing(freeze_path, freeze_required(settings_path, root) if required is None else required)
    if missing:
        raise SystemExit("refused: the freeze does not list: %s" % ", ".join(missing))
    with open(settings_path) as f:
        s = json.load(f)
    if resume_from is not None:
        if stage != "measure":
            raise SystemExit("refused: --resume-from is for the measure only")
        if not core.RUN_ID.match(resume_from) or resume_from == run_id:
            raise SystemExit("refused: --resume-from must name another run")
        s["resume_from"] = resume_from
    errors = core.check_settings(s, run_id, stage, HERE)
    if errors:
        raise SystemExit("refused: " + "; ".join(errors))
    sp = s["stages"][stage]
    differ = ["%s: %r in the settings, %r frozen" % (k, sp.get(k), v) for k, v in FROZEN[stage].items()
              if sp.get(k) != v]
    if differ:
        raise SystemExit("refused: the options of %s differ from the frozen ones: %s" % (stage, "; ".join(differ)))
    return s, stage_options(s, stage)


def describe(stage, run_id, opts, resume_from=None):
    gpu = opts.get("gpu", "none (no gpu option passed)")
    return ("stage %s, run %s: gpu %s, cpu %s, memory %s MiB, timeout %s s%s"
            % (stage, run_id, gpu, opts["cpu"], opts["memory"], opts["timeout"],
               ", resume from %s" % resume_from if resume_from else ""))


def deploy():
    subprocess.run([sys.executable, "-m", "modal", "deploy", DEPLOY_REF], cwd=HERE, check=True,
                   env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))


def _listing(vol, path):
    """{path relative to `path`: (size, mtime)} of the files under path on the volume (its API, free)."""
    try:
        entries = vol.listdir(path, recursive=True)
    except Exception:  # noqa: BLE001  a missing folder
        return {}
    out = {}
    for e in entries:
        if int(e.type) == 1:  # FileEntryType.FILE
            p = e.path.lstrip("/")
            out[p[len(path) + 1:] if p.startswith(path + "/") else p] = (e.size, e.mtime)
    return out


def _read(vol, path):
    return b"".join(vol.read_file(path))


def guard_test(fn, s, run_id, opts, wait_s=1200):
    """The relaunch guard's test, at stage 0: the function called twice under one run name; the second call must stop
    as relaunched and touch nothing but state.json."""
    import modal
    vol = modal.Volume.from_name(RESULTS_VOLUME)
    gid = run_id + "-guard"
    base = "runs/" + gid
    if _listing(vol, base):
        raise SystemExit("refused: %s already exists on the volume" % base)
    first = fn.with_options(**opts).spawn(s, gid, "guard").get(timeout=wait_s)
    before = _listing(vol, base)
    second = fn.with_options(**opts).spawn(s, gid, "guard").get(timeout=wait_s)
    time.sleep(2)
    after = _listing(vol, base)
    state = json.loads(_read(vol, base + "/state.json"))
    changed = sorted(p for p in set(before) | set(after) if before.get(p) != after.get(p))
    out = {"first": first, "second": second, "changed_files": changed,
           "containers_in_state": len(state.get("containers", [])),
           "second_stopped": (state.get("containers") or [{}])[-1].get("stopped", "")}
    out["ok"] = (bool(first.get("ok")) and second.get("error") == "started again by Modal: stopped"
                 and changed == ["state.json"] and "settings.json" in after and out["containers_in_state"] == 2
                 and out["second_stopped"].startswith("started again by Modal: stopped"))
    return out


def launch(s, stage, run_id, opts):
    """Deploy modal_nemo_eval.py as it is, then hand the stage over; returns the call's id (and the guard test's
    result at stage 0)."""
    deploy()
    import modal
    fn = modal.Function.from_name(APP_NAME, "run")
    guard = None
    if stage == "stage0":
        guard = guard_test(fn, s, run_id, opts)
        print("guard test: %s" % json.dumps({k: guard[k] for k in ("ok", "changed_files", "containers_in_state")}),
              flush=True)
        if not guard["ok"]:
            raise SystemExit("stage 0 not launched: the relaunch guard test failed: %s" % json.dumps(guard))
    call = fn.with_options(**opts).spawn(s, run_id, stage)
    return call.object_id, guard


def main(argv):
    ap = argparse.ArgumentParser(prog="launch_nemo_eval.py")
    ap.add_argument("--settings", required=True)
    ap.add_argument("--stage", required=True, choices=sorted(FROZEN))
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--freeze", required=True, help="the freeze: its | path | md5 | table freezes the reviewed files")
    ap.add_argument("--resume-from", default=None)
    ap.add_argument("--check-only", action="store_true", help="the checks and the options, nothing at Modal")
    a = ap.parse_args(argv)
    s, opts = prepare(a.settings, a.stage, a.run_id, a.freeze, a.resume_from)
    print("options: " + describe(a.stage, a.run_id, opts, a.resume_from), flush=True)
    if a.check_only:
        print("check only: nothing sent to Modal", flush=True)
        return 0
    call_id, _ = launch(s, a.stage, a.run_id, opts)
    print("handed over: run %s, stage %s, call %s" % (a.run_id, a.stage, call_id), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
