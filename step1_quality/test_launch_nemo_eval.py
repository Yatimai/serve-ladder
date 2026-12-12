"""Test of launch_nemo_eval.py without Modal: prepare(), main(--check-only) and guard_test() with fakes run; deploy()
and launch() are replaced by functions that fail if called, so nothing reaches Modal.
Cases: the options printed for each stage (stage 0 without any gpu option); an option or a time limit that differs
from the frozen ones is refused; the dry run and the measure refused until stage 0's values (and, for the measure,
the sentences) are frozen; --resume-from only for the measure and another run; every stage refused without a
freeze, and a freeze whose file changed is refused; a freeze must list the app's file, the launcher, every
file the image takes and the stage's settings file; the relaunch guard test (two calls
under one run name, only state.json touched) passes on a fake volume
where the function's start is nemo_eval_core.begin_run, and fails when the second call touches another file; the
reference given to modal deploy resolves to the app, as the CLI resolves it (nothing is sent).
Usage (a Python that has the modal client):
  PYTHONDONTWRITEBYTECODE=1 python -I -B test_launch_nemo_eval.py <empty folder>
"""
import contextlib
import copy
import hashlib
import io
import json
import os
import re
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import launch_nemo_eval as ln  # noqa: E402
import nemo_eval_core as core  # noqa: E402


def _no_modal(*a, **k):
    raise AssertionError("Modal was called")


ln.deploy = _no_modal
ln.launch = _no_modal


def refused(fn, *args, **kw):
    try:
        fn(*args, **kw)
    except SystemExit as e:
        return str(e)
    return None


class FakeEntry:
    def __init__(self, path, size, mtime):
        self.path, self.size, self.mtime, self.type = path, size, mtime, 1


class FakeVolume:
    def __init__(self, root):
        self.root = root

    def listdir(self, path, recursive=False):
        base = os.path.join(self.root, path)
        if not os.path.isdir(base):
            raise FileNotFoundError(path)
        out = []
        for d, _, names in os.walk(base):
            for n in names:
                p = os.path.join(d, n)
                st = os.stat(p)
                out.append(FakeEntry(os.path.relpath(p, self.root), st.st_size, st.st_mtime_ns))
        return out

    def read_file(self, path):
        with open(os.path.join(self.root, path), "rb") as f:
            yield f.read()


class FakeCall:
    def __init__(self, result):
        self.result = result

    def get(self, timeout=None):
        return self.result


class FakeFn:
    """The deployed function's start, on a fake volume: what modal_nemo_eval.run does at stage "guard"."""

    def __init__(self, root, extra_write=False):
        self.root, self.extra_write, self.options = root, extra_write, []

    def with_options(self, **opts):
        self.options.append(opts)
        return self

    def spawn(self, s, run_id, stage):
        vol = os.path.join(self.root, "runs", run_id)
        status, state = core.begin_run(vol, s, run_id, stage, lambda: None)
        time.sleep(0.01)
        if status == "relaunched":
            if self.extra_write:  # a broken guard: it writes another file
                with open(os.path.join(vol, "settings.json"), "w") as f:
                    f.write("{}")
            return FakeCall({"run_id": run_id, "error": "started again by Modal: stopped"})
        core.write_json(os.path.join(vol, "settings.json"), s)
        state["containers"][-1]["stopped"] = "guard stage: start checks only"
        core.write_json(os.path.join(vol, "state.json"), state)
        return FakeCall({"run_id": run_id, "stage": stage, "ok": True})


def main():
    work = sys.argv[1]
    if os.listdir(work):
        sys.exit("the work folder must be empty")
    settings = os.path.join(HERE, "nemo_eval_settings.json")
    with open(settings) as f:
        s = json.load(f)
    checks = []

    def check(name, ok, *details):
        checks.append((name, bool(ok), details))

    def write(name, data):
        p = os.path.join(work, name)
        with open(p, "w") as f:
            json.dump(data, f)
        return p

    # the freeze, required at every stage: its | path | md5 | table, the paths from `root`
    root = os.path.join(work, "root")
    os.makedirs(os.path.join(root, "d"))
    with open(os.path.join(root, "d", "a.txt"), "w") as f:
        f.write("a\n")
    freeze = os.path.join(work, "freeze.md")
    with open(freeze, "w") as f:
        f.write("# freeze\n\n| file | md5 |\n|---|---|\n| d/a.txt | %s |\n" % hashlib.md5(b"a\n").hexdigest())
    g = {"freeze_path": freeze, "root": root, "required": ()}  # what a freeze must list: tried apart below
    check("an unchanged freeze passes", ln.frozen_differences(freeze, root) == [])
    for stage in ("stage0", "dry_run", "measure"):
        msg = refused(ln.prepare, settings, stage, "m1-x_20261128_1")
        check("without a freeze, %s is refused" % stage, msg == "refused: a freeze is required (--freeze)", msg)
    s0, opts0 = ln.prepare(settings, "stage0", "m1-stage0_20261128_1", **g)
    check("stage 0: no gpu option at all, 8 processors, 32 GiB, 7,200 s",
          opts0 == {"cpu": 8, "memory": 32768, "timeout": 7200}, opts0)
    check("stage 0 printed without a GPU", "gpu none (no gpu option passed)" in ln.describe("stage0", "x", opts0))
    msg = refused(ln.prepare, settings, "dry_run", "m1-dry_20261128_1", **g)
    check("the dry run is refused until stage 0's values are frozen", msg and "not frozen yet" in msg, msg)
    frozen = copy.deepcopy(s)
    frozen["datasets"]["mmlu_pro"]["md5"] = {"a": "b"}
    for rel in frozen["datasets"]["prepared"]:
        frozen["datasets"]["prepared"][rel]["md5"] = "0" * 32
    pf = write("frozen.json", frozen)
    _, opts1 = ln.prepare(pf, "dry_run", "m1-dry_20261128_1", **g)
    check("dry run: one B200, 16 processors, 128 GiB, 9,000 s",
          opts1 == {"gpu": "B200", "cpu": 16, "memory": 131072, "timeout": 9000}, opts1)
    msg = refused(ln.prepare, pf, "measure", "m1-measure_20261128_1", **g)
    check("the measure is refused until the sentences are frozen", msg and "the sentences are not frozen" in msg,
          msg)
    frozen2 = copy.deepcopy(frozen)
    frozen2["phrases"]["frozen_by_author"] = True
    pf2 = write("frozen2.json", frozen2)
    _, opts2 = ln.prepare(pf2, "measure", "m1-measure_20261128_1", **g)
    check("measure: one B200, 16 processors, 128 GiB, 25,200 s",
          opts2 == {"gpu": "B200", "cpu": 16, "memory": 131072, "timeout": 25200}, opts2)
    for stage, key, value in (("stage0", "timeout_s", 4000), ("stage0", "gpu", "B200"), ("dry_run", "timeout_s", 3700),
                              ("dry_run", "cpu", 9), ("dry_run", "memory_mib", 65536), ("dry_run", "gpu", "H100"),
                              ("measure", "timeout_s", 30000)):
        bad = copy.deepcopy(frozen2)
        bad["stages"][stage][key] = value
        msg = refused(ln.prepare, write("bad_%s_%s.json" % (stage, key), bad), stage, "m1-x_20261128_1", **g)
        check("%s with %s = %r is refused (frozen: %r)" % (stage, key, value, ln.FROZEN[stage].get(key)),
              msg and ("differ from the frozen ones" in msg or "GPU" in msg), msg)
    check("--resume-from is refused at stage 0 and for the same run",
          refused(ln.prepare, pf2, "stage0", "m1-a", resume_from="m1-b", **g)
          and refused(ln.prepare, pf2, "measure", "m1-a", resume_from="m1-a", **g))
    s_r, _ = ln.prepare(pf2, "measure", "m1-a_20261128_2", resume_from="m1-a_20261128_1", **g)
    check("--resume-from for the measure puts resume_from in the settings sent", s_r.get("resume_from")
          == "m1-a_20261128_1")
    # main --check-only: the options printed, nothing at Modal; the freeze's paths from the folder holding serve-ladder/
    def freeze_of(names, path, header="| file | md5 |"):
        with open(path, "w") as f:
            f.write("# freeze\n\n%s\n|---|---|\n" % header + "".join(
                "| %s | %s |\n" % (n, core.md5_file(os.path.join(ln.ROOT, n))) for n in names))
        return path

    need = ln.freeze_required(settings)
    real_freeze = freeze_of(need, os.path.join(work, "freeze_real.md"))
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = ln.main(["--settings", settings, "--stage", "stage0", "--run-id", "m1-stage0_20261128_1", "--freeze", real_freeze,
                      "--check-only"])
    out = buf.getvalue()
    check("--check-only: options printed, nothing sent", rc == 0 and "options: stage stage0" in out
          and "timeout 7200 s" in out and "nothing sent to Modal" in out, out)
    err = io.StringIO()
    with contextlib.redirect_stderr(err):
        msg = refused(ln.main, ["--settings", settings, "--stage", "stage0", "--run-id", "m1-stage0_20261128_1",
                                "--check-only"])
    check("main without --freeze stops before any check (argparse: the argument is required)",
          msg == "2" and "--freeze" in err.getvalue(), msg, err.getvalue()[-200:])
    # what a freeze must list, read again from the image's lines of modal_nemo_eval.py
    source = open(os.path.join(HERE, "modal_nemo_eval.py")).read()
    taken = re.findall(r'add_local_file\(os.path.join\(HERE, "([^"]+)"\)', source) + [
        n + ".py" for n in re.findall(r'"(\w+)"', source.split(".add_local_python_source(")[1].split(")")[0])]
    for d in re.findall(r'add_local_dir\(os.path.join\(HERE, "([^"]+)"\)', source):
        taken += [os.path.join(d, n) for n in os.listdir(os.path.join(HERE, d))]
    names = taken + ["modal_nemo_eval.py", "launch_nemo_eval.py"]
    want = {os.path.relpath(os.path.join(HERE, n), ln.ROOT) for n in names} | {os.path.relpath(settings, ln.ROOT)}
    check("a freeze must list the app's file, the launcher, every file the image takes, the settings file",
          set(need) == want and len(need) == len(want) == 18, sorted(set(need) ^ want), len(need))
    args = ["--settings", settings, "--stage", "stage0", "--run-id", "m1-stage0_20261128_1", "--check-only", "--freeze"]
    msg = refused(ln.main, args + [freeze_of(need[:-1], os.path.join(work, "freeze_no_settings.md"))])
    check("a freeze that does not list the stage's settings file is refused, naming it",
          msg == "refused: the freeze does not list: " + os.path.relpath(settings, ln.ROOT), msg)
    probe = os.path.relpath(os.path.join(HERE, "probe_s.py"), ln.ROOT)  # named apart from need
    others = [n for n in need if n != probe]
    msg = refused(ln.main, args + [freeze_of(others, os.path.join(work, "freeze_no_probe.md"))])
    check("a freeze that does not list a file the image takes (probe_s.py) is refused, naming it",
          probe in need and msg == "refused: the freeze does not list: " + probe, msg)
    msg = refused(ln.main, args + [freeze_of(others, os.path.join(work, "freeze_probe_head.md"), "| %s | x |" % probe)])
    check("a file named in the freeze without its md5 (here in the header line) is not listed",
          msg == "refused: the freeze does not list: " + probe, msg)
    # a freeze: a changed file is refused
    with open(os.path.join(root, "d", "a.txt"), "a") as f:
        f.write("changed\n")
    check("a file changed after the freeze is refused", "d/a.txt" in (refused(ln.prepare, settings, "stage0", "m1-x",
                                                                           freeze_path=freeze, root=root) or ""))
    # the relaunch guard test, on a fake volume
    vroot = os.path.join(work, "vol")
    fn = FakeFn(vroot)
    import types
    fake_modal = types.SimpleNamespace(Volume=types.SimpleNamespace(from_name=lambda name: FakeVolume(vroot)))
    sys.modules["modal"] = fake_modal  # guard_test imports modal inside: it gets the fake volume
    try:
        res = ln.guard_test(fn, s0, "m1-stage0_20261128_1", opts0)
        vroot2 = os.path.join(work, "vol2")
        fake_modal.Volume.from_name = lambda name: FakeVolume(vroot2)
        res_bad = ln.guard_test(FakeFn(vroot2, extra_write=True), s0, "m1-stage0_20261128_1", opts0)
    finally:
        del sys.modules["modal"]
    check("guard test: the second call stops as relaunched, only state.json touched",
          res["ok"] and res["changed_files"] == ["state.json"] and res["containers_in_state"] == 2, res)
    check("guard test: both calls passed stage 0's options, without a gpu", fn.options == [opts0, opts0], fn.options)
    check("guard test: a second call that touches another file fails the test", not res_bad["ok"]
          and "settings.json" in res_bad["changed_files"], res_bad["changed_files"])
    # the reference given to modal deploy resolves to the app, as the CLI resolves it (nothing is sent)
    import importlib
    importlib.import_module("modal")
    from modal.cli.import_refs import import_app_from_ref, parse_import_ref
    os.chdir(HERE)
    app = import_app_from_ref(parse_import_ref(ln.DEPLOY_REF, command="modal deploy"), base_cmd="modal deploy")
    check("the deploy reference resolves to the app serve-ladder-step1", app.name == ln.APP_NAME == "serve-ladder-step1")
    import modal_nemo_eval as m
    source = open(os.path.join(HERE, "modal_nemo_eval.py")).read()
    check("the function's decorator holds no GPU (stage 0's resources only)",
          "gpu=" not in source.split("@APP.function(")[1].split(")")[0] and m.APP.name == ln.APP_NAME)
    image_part = source.split("image = (modal.Image.from_registry(IMAGE_VLLM)")[1].split("\n\n")[0]
    check("the image installs git, then checks it is there; the tool's start check requires it",
          '"apt-get update && apt-get install -y --no-install-recommends git", "git --version",' in image_part
          and '"command -v git")' in image_part and 'out["git"] is not None' in source)
    nbad = 0
    for name, ok, details in checks:
        print("%-100s %s %s" % (name[:100], "ok" if ok else "FAILED", " ".join(str(x) for x in details)[:300]
                                if not ok else ""))
        nbad += not ok
    print("%d checks, %d failed" % (len(checks), nbad))
    sys.exit(1 if nbad else 0)


if __name__ == "__main__":
    main()
