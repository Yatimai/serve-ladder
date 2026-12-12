"""serve-ladder step4_remedies: the tests of machine_state.py (the record of the machine's state).

Usage: PYTHONDONTWRITEBYTECODE=1 python3 -I -B test_machine_state.py <empty scratch folder>
Prints one line per check ("ok" or "FAILED"), then one line per planted defect ("seen" or "MISSED"); exit code 0
when every check holds and every planted defect is seen. The scratch folder keeps the fabricated trees and records
(about 400 MB of small files). It runs the record as a program several times for each planted defect: allow about
three minutes.

The record is tried on fabricated trees in place of /proc and /sys/fs/cgroup (a whole cgroup v2 container; cgroup
v1 in its three layouts; nothing at all: no cgroup, no /proc/pressure, none of the processes looked for; files lost
while it runs; files that hold rubbish), as a program (its lines, its last line on SIGTERM, a file it cannot write)
and on this PC's own /proc. The function of the freeze program, throttle_rise(), is tried on records that are whole,
cut short, empty or missing. Nothing may raise: a file that is absent stops neither the record nor the function.

Planted defects: each one is a change of machine_state.py's text, loaded as a module and run as a program; the same
checks must then fail.
"""
import ast
import json
import os
import signal
import subprocess
import sys
import time
import types

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import machine_state  # noqa: E402

LAUNCHER = os.path.join(HERE, "..", "step2_cost", "modal_cost.py")
PYTHON = "/usr/local/bin/python3"
SERVER = [PYTHON, "/usr/local/bin/vllm", "serve", "/models/nemotron", "--served-model-name", "nemotron", "--port"]
ENGINE = ["VLLM::EngineCore"]
CLIENT = [PYTHON, "-c", "import gc, sys; gc.disable(); sys.path.insert(0, '/plugins'); import hybrid_trace; "
                        "hybrid_trace.install(); sys.argv = ['vllm'] + sys.argv[1:]; "
                        "from vllm.entrypoints.cli.main import main; main()",
          "bench", "serve", "--backend", "openai", "--base-url", "http://127.0.0.1:8000"]
OTHERS = {"1": [PYTHON, "-m", "modal._container_entrypoint"],
          "400": ["/usr/local/bin/vllm-router", "--port", "8000", "--policy", "round_robin"],
          "401": ["nvidia-smi", "--query-gpu=uuid", "-lms", "200"],
          "402": [PYTHON, "machine_state.py", "/tmp/run/machine_state.jsonl", "1"],
          "403": ["bash", "-c", "vllm bench serve --backend openai"],
          "404": [],  # a kernel thread: an empty command line
          "406": ["/usr/bin/tool", "serve", "--port", "9"],
          "407": [PYTHON, "-c", "print('vllm serve')"],
          "408": ["/usr/bin/tool", b"\xff\xfe not text"]}  # an argument that is not UTF-8
FIVE = {"101": (SERVER + ["8001"], 1), "102": (SERVER + ["8002"], 1), "201": (ENGINE, 101), "202": (ENGINE, 102),
        "301": (CLIENT, 1)}
PRESSURE = "some avg10=0.00 avg60=0.10 avg300=0.25 total=%d\nfull avg10=0.00 avg60=0.00 avg300=0.00 total=0\n\n"
STAT = "cpu  100 0 50 1000 5 0 3 7 0 0\ncpu0 100 0 50 1000 5 0 3 7 0 0\nintr 12345 0 0\n"
V2_STAT = ("usage_usec 5000\nuser_usec 3000\nsystem_usec 2000\nnr_periods 40\nnr_throttled %d\nthrottled_usec %d\n"
           "nr_bursts 0\nburst_usec 0\n")
V1_STAT = "nr_periods 40\nnr_throttled %d\nthrottled_time %d\n"
EVENTS = "low 0\nhigh 0\nmax 2\noom 0\noom_kill 0\noom_group_kill 0\n"
MAIN_GUARD = ast.parse('__name__ == "__main__"').body[0].value
PATIENCE_S = 10  # how long a run of the program is waited for (its own runs take well under a second)
# run in one child process: main() of the file given, once for each list of arguments, one JSON line each
DRIVER = """
import contextlib, importlib.util, io, json, sys
spec = importlib.util.spec_from_file_location("machine_state_tried", sys.argv[1])
g = importlib.util.module_from_spec(spec)
spec.loader.exec_module(g)
for argv in json.loads(sys.argv[2]):
    out = io.StringIO()
    try:
        with contextlib.redirect_stdout(out):
            rc = g.main(argv)
    except Exception as e:
        rc = "crash: %s" % type(e).__name__
    print(json.dumps([rc, out.getvalue()]), flush=True)
"""


def put(path, content):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb" if isinstance(content, bytes) else "w") as f:
        f.write(content)


def process(proc, pid, argv, ppid=1):
    put(os.path.join(proc, pid, "cmdline"),
        b"".join((a if isinstance(a, bytes) else a.encode()) + b"\0" for a in argv))
    put(os.path.join(proc, pid, "schedstat"), "%d 200 3\n" % (1000 + int(pid)))
    put(os.path.join(proc, pid, "stat"),
        "%s (a name (x) y) S %d %s %s 0 -1 4194560 100 0 0 0\n" % (pid, ppid, pid, pid))


def tree(root, kind):
    """A fabricated machine: its /proc and its /sys/fs/cgroup; kind: "v2", "v1" (cpu,cpuacct), "v1_cpu" (the
    folder is named cpu, as gVisor's), "v1_path" (the cgroup's path of /proc/self/cgroup exists under the mount),
    "v2_nested" (the same for cgroup v2), "bare" (no cgroup, no pressure, no stat, none of the five processes)."""
    proc, cgroup = os.path.join(root, "proc"), os.path.join(root, "cgroup")
    for pid, argv in OTHERS.items():
        process(proc, pid, argv)
    os.makedirs(os.path.join(proc, "405"), exist_ok=True)  # a process that ended meanwhile: no command line
    put(os.path.join(proc, "uptime"), "100.0 200.0\n")
    if kind == "bare":
        return proc, cgroup
    for pid, (argv, ppid) in FIVE.items():
        process(proc, pid, argv, ppid)
    for k, name in enumerate(("cpu", "memory", "io")):
        put(os.path.join(proc, "pressure", name), PRESSURE % (1000 + k))
    put(os.path.join(proc, "stat"), STAT)
    if kind in ("v2", "v2_nested"):
        folder = os.path.join(cgroup, "kubepods", "pod1") if kind == "v2_nested" else cgroup
        put(os.path.join(proc, "self", "cgroup"), "0::/kubepods/pod1\n" if kind == "v2_nested" else "0::/\n")
        put(os.path.join(folder, "cpu.stat"), V2_STAT % (3, 1500))
        put(os.path.join(folder, "memory.events"), EVENTS)
        put(os.path.join(folder, "cpu.max"), "3200000 100000\n")
        if kind == "v2_nested":  # the mount's root holds the whole machine's numbers: not the container's
            put(os.path.join(cgroup, "cpu.stat"), V2_STAT % (999, 999999))
            put(os.path.join(cgroup, "memory.events"), EVENTS.replace("max 2", "max 999"))
    else:
        name = {"v1": "cpu,cpuacct", "v1_cpu": "cpu", "v1_path": "cpu,cpuacct"}[kind]
        path = "/docker/abc" if kind == "v1_path" else "/"
        folder = os.path.join(cgroup, name, "docker", "abc") if kind == "v1_path" else os.path.join(cgroup, name)
        put(os.path.join(proc, "self", "cgroup"), "13:memory:%s\n12:%s:%s\n1:name=systemd:%s\n"
            % (path, "cpu" if kind == "v1_cpu" else "cpu,cpuacct", path, path))
        put(os.path.join(folder, "cpu.stat"), V1_STAT % (3, 1500000))
        put(os.path.join(folder, "cpu.cfs_quota_us"), "3200000\n")
        put(os.path.join(folder, "cpu.cfs_period_us"), "100000\n")
        if kind == "v1_path":  # neither the mount's root nor another controller's folder is the container's
            put(os.path.join(cgroup, name, "cpu.stat"), V1_STAT % (999, 999999))
            put(os.path.join(cgroup, "memory", "docker", "abc", "cpu.stat"), V1_STAT % (999, 999999))
    return proc, cgroup


def attempt(fn, *args, **kwargs):
    """fn(...), or the crash as a text: a crash is a failed result, never raised."""
    try:
        return fn(*args, **kwargs)
    except Exception as e:  # noqa: BLE001
        return "crash: %s: %s" % (type(e).__name__, e)


def lines_of(g, proc, cgroup, n=2, scan_every=None, between=None):
    """The start line and n lines of a Recorder on a fabricated tree; between(k) runs before the line k."""
    def record():
        r = g.Recorder(proc, cgroup) if scan_every is None else g.Recorder(proc, cgroup, scan_every=scan_every)
        out = [r.start(1.0)]
        for k in range(n):
            if between:
                between(k)
            out.append(r.sample())
        return json.loads(json.dumps(out))  # as the file holds them
    return attempt(record)


def good(lines, n):
    return isinstance(lines, list) and len(lines) == n and all(isinstance(x, dict) for x in lines)


def absent_of(lines, k):
    return sorted(lines[k].get("absent", {})) if good(lines, len(lines)) else None


def read_record(path):
    """The lines of a record's file, or a text when one of them is not JSON."""
    try:
        with open(path) as f:
            return [json.loads(text) for text in f.read().split("\n") if text]
    except (OSError, ValueError) as e:
        return "unreadable: %s" % type(e).__name__


def program(script, args, sig=None, wait_lines=None):
    """Run the record as a program; with `sig`, send it once the output file has wait_lines lines. Returns (exit
    code or a text, what it printed)."""
    cmd = [sys.executable, "-I", "-B", script] + args
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                         env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
    try:
        if sig is not None:
            deadline = time.time() + PATIENCE_S
            while time.time() < deadline and p.poll() is None:
                got = read_record(args[0])
                if isinstance(got, list) and len(got) >= wait_lines:
                    break
                time.sleep(0.01)
            else:
                ended = p.poll() is not None
                p.kill()
                return "ended before its lines" if ended else "no line in time", p.communicate()[0]
            p.send_signal(sig)
        out = p.communicate(timeout=PATIENCE_S)[0]
        return p.returncode, out
    except subprocess.TimeoutExpired:
        p.kill()
        return "still running", p.communicate()[0]


def mains(script, cases):
    """main(argv) of the file `script` for each argv of `cases`, in one child process: [(exit code, what it
    printed)]; a call that gave no answer in time (the child is then killed) is written as such."""
    cmd = [sys.executable, "-I", "-B", "-c", DRIVER, script, json.dumps(cases)]
    try:
        out = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, timeout=PATIENCE_S,
                             env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1")).stdout
    except subprocess.TimeoutExpired as e:
        out = e.stdout.decode() if isinstance(e.stdout, bytes) else (e.stdout or "")
    got = []
    for line in out.split("\n"):
        try:
            rc, printed = json.loads(line)
            got.append((rc, printed))
        except ValueError:
            pass
    return got + [("no answer", "")] * (len(cases) - len(got))


def no_effect_at_import(path):
    """The module's own code is a docstring, imports, constants, functions, classes and the __main__ guard."""
    with open(path, encoding="utf-8") as f:
        tree_ = ast.parse(f.read())
    odd = []
    for k, node in enumerate(tree_.body):
        if k == 0 and isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant):
            continue
        if isinstance(node, (ast.Import, ast.ImportFrom, ast.FunctionDef, ast.ClassDef)):
            continue
        if isinstance(node, ast.Assign) and all(isinstance(t, ast.Name) for t in node.targets) \
                and not any(isinstance(x, ast.Call) for x in ast.walk(node.value)):
            continue
        if isinstance(node, ast.If) and ast.dump(node.test) == ast.dump(MAIN_GUARD):
            continue
        odd.append(type(node).__name__)
    return odd


def suite(g, script, scratch):
    """Every check on the module g and on its file run as a program: [(name, ok, details)]."""
    checks = []

    def check(name, ok, *details):
        checks.append((name, bool(ok)) + details)

    def start(lines):
        return lines[0].get("start", {})

    def stat_of(lines, k):
        return lines[k].get("cpu.stat", {})

    # 0. the parsers
    def parsed(fn, text):
        try:
            return fn(text)
        except (ValueError, IndexError):
            return "refused"
        except Exception as e:  # noqa: BLE001
            return "crash: %s" % type(e).__name__
    calm = {"avg10": 0.0, "avg60": 0.0, "avg300": 0.0, "total": 0}
    r = parsed(g.parse_pressure, "some avg10=1.50 avg60=0.00 avg300=0.25 total=7\n\nfull avg10=0.00 avg60=0.00 "
                                 "avg300=0.00 total=0\n")
    check("parse: a pressure file, its decimals as decimals, its total as a whole number, a blank line passed",
          r == {"some": {"avg10": 1.5, "avg60": 0.0, "avg300": 0.25, "total": 7}, "full": calm}
          and type(r["some"]["total"]) is int and type(r["some"]["avg60"]) is float, r)
    r = [parsed(g.parse_pressure, text) for text in ("", "\n\n", "some avg10\n", "some avg10=x\n")]
    check("parse: a pressure file that is empty or rubbish is refused", r == ["refused"] * 4, r)
    r = [parsed(g.parse_cpu_ticks, text) for text in ("cpu  1 2 3\ncpu0 4 5 6\n", "cpu 5")]
    check("parse: the first line of /proc/stat", r == [[1, 2, 3], [5]], r)
    r = [parsed(g.parse_cpu_ticks, text) for text in ("cpu\n", "", "intr 1 2\ncpu 1 2\n", "cpu 1 x\n", "cpux 1 2\n")]
    check("parse: a /proc/stat without numbers, empty, or that begins with another line is refused",
          r == ["refused"] * 5, r)
    r = [parsed(g.parse_counters, text) for text in ("a 1\nb 2\n", "x\ny 1 2\n\nz 3\n")]
    check("parse: a file of counters, its lines of another shape passed", r == [{"a": 1, "b": 2}, {"z": 3}], r)
    r = [parsed(g.parse_counters, text) for text in ("", "x\n", "a b\n")]
    check("parse: a file without a counter is refused", r == ["refused"] * 3, r)
    r = [parsed(g.parse_schedstat, text) for text in ("1 2 3\n", "1 2\n", "1 2 3 4\n", "", "a b c\n")]
    check("parse: a schedstat is three numbers", r == [[1, 2, 3]] + ["refused"] * 4, r)
    r = [parsed(g.parse_text, text) for text in (" max 100000 \n", "", " \n")]
    check("parse: a line of text, never empty", r == ["max 100000", "refused", "refused"], r)
    r = [parsed(g.parse_int, text) for text in (" -1\n", "100000", "", "x", "1 2")]
    check("parse: a whole number", r == [-1, 100000, "refused", "refused", "refused"], r)

    # 1. which process is which
    roles = [("the engine's title", ENGINE, "engine"),
             ("an engine of a data-parallel rank", ["VLLM::EngineCore_DP0"], "engine"),
             ("the API server's command", SERVER + ["8001"], "api_server"),
             ("vllm serve alone", ["vllm", "serve"], "api_server"),
             ("an API server's title", ["VLLM::APIServer_0"], "api_server"),
             ("the launcher's client", CLIENT, "client"),
             ("vllm bench serve as a command",
              [PYTHON, "/usr/local/bin/vllm", "bench", "serve", "--backend", "openai"], "client")]
    roles += [("another process (%s)" % pid, argv, None) for pid, argv in sorted(OTHERS.items())
              if all(isinstance(a, str) for a in argv)]
    for name, argv, role in roles:
        check("role: %s" % name, attempt(g.role_of, argv) == role, attempt(g.role_of, argv))
    with open(LAUNCHER, encoding="utf-8") as f:
        launcher = f.read()
    check("the launcher starts its programs as the roles expect",
          'cmd = ["vllm", "serve", self.model["dir"]' in launcher and 'return CLIENT + ["bench", "serve"' in launcher
          and "from vllm.entrypoints.cli.main import main; main()" in launcher)

    # 2. a whole container in cgroup v2
    proc, cgroup = tree(os.path.join(scratch, "v2"), "v2")
    lines = lines_of(g, proc, cgroup)
    ok = good(lines, 3)
    check("cgroup v2: the first line holds the quota (cpu.max), nothing absent",
          ok and start(lines).get("quota") == {"cpu.max": "3200000 100000"} and "absent" not in lines[0]
          and start(lines).get("interval_s") == 1.0 and start(lines).get("proc") == proc
          and sorted(start(lines)) == ["cgroup", "clock_ticks_per_s", "interval_s", "kernel", "pid", "proc", "quota",
                                       "scan_every_lines"], lines)
    check("cgroup v2: the first line says the kernel, the clock ticks, the process and the pace of looking",
          ok and start(lines).get("kernel") == os.uname().release and start(lines).get("pid") == os.getpid()
          and start(lines).get("clock_ticks_per_s") == os.sysconf("SC_CLK_TCK")
          and start(lines).get("scan_every_lines") == 1 and start(lines).get("cgroup") == cgroup, ok and start(lines))
    check("cgroup v2: the pressure of cpu, memory and io",
          ok and sorted(lines[1].get("pressure", {})) == ["cpu", "io", "memory"]
          and lines[1]["pressure"]["memory"] == {"some": {"avg10": 0.0, "avg60": 0.1, "avg300": 0.25, "total": 1001},
                                                 "full": {"avg10": 0.0, "avg60": 0.0, "avg300": 0.0, "total": 0}}
          and type(lines[1]["pressure"]["memory"]["some"]["total"]) is int, ok and lines[1].get("pressure"))
    check("cgroup v2: the steal column of /proc/stat", ok and lines[1].get("steal") == 7
          and lines[1].get("cpu_ticks") == [100, 0, 50, 1000, 5, 0, 3, 7, 0, 0], ok and lines[1].get("cpu_ticks"))
    check("cgroup v2: the schedstat of the five processes, and of no other",
          ok and lines[1].get("schedstat") == {pid: [1000 + int(pid), 200, 3] for pid in FIVE}
          and lines[2].get("schedstat") == lines[1].get("schedstat"), ok and lines[1].get("schedstat"))
    check("cgroup v2: who the five processes are (role, parent, port), written once",
          ok and lines[1].get("processes") == {
              "101": {"role": "api_server", "ppid": 1, "port": "8001"},
              "102": {"role": "api_server", "ppid": 1, "port": "8002"},
              "201": {"role": "engine", "ppid": 101, "port": None},
              "202": {"role": "engine", "ppid": 102, "port": None},
              "301": {"role": "client", "ppid": 1, "port": None}} and "processes" not in lines[2],
          ok and lines[1].get("processes"))
    check("cgroup v2: cpu.stat with nr_throttled and throttled_usec, and memory.events",
          ok and stat_of(lines, 1).get("nr_throttled") == 3 and stat_of(lines, 1).get("throttled_usec") == 1500
          and stat_of(lines, 1).get("nr_periods") == 40 and lines[1].get("memory.events", {}).get("max") == 2
          and lines[2].get("cpu.stat") == lines[1]["cpu.stat"], ok and lines[1].get("cpu.stat"))
    check("cgroup v2: nothing absent, no error, the time of each line",
          ok and all("absent" not in x and "error" not in x and "gone" not in x for x in lines)
          and all(isinstance(x.get("t"), float) for x in lines)
          and all(isinstance(x.get("took_ms"), float) and 0 < x["took_ms"] < 5000 for x in lines[1:]),
          ok and [sorted(x) for x in lines])

    def timed():
        r = g.Recorder(proc, cgroup)
        r.start(1.0)
        before = time.perf_counter()
        line = r.sample()
        return line.get("took_ms"), (time.perf_counter() - before) * 1000
    got = attempt(timed)
    check("the time of a line is in milliseconds, close to the time the line took",
          isinstance(got, tuple) and isinstance(got[0], float) and 0.3 * got[1] <= got[0] <= got[1] + 0.001, got)

    # 3. cgroup v1, the three layouts; a nested cgroup v2
    for kind, what in (("v1", "cpu,cpuacct"), ("v1_cpu", "a folder named cpu"),
                       ("v1_path", "the cgroup's own folder")):
        proc, cgroup = tree(os.path.join(scratch, kind), kind)
        lines = lines_of(g, proc, cgroup)
        ok = good(lines, 3)
        check("cgroup v1 (%s): the quota of the old names, cpu.max written absent" % what,
              ok and start(lines).get("quota") == {"cpu.cfs_quota_us": 3200000, "cpu.cfs_period_us": 100000}
              and absent_of(lines, 0) == ["cpu.max"], ok and lines[0])
        check("cgroup v1 (%s): cpu.stat with nr_throttled and throttled_time" % what,
              ok and lines[1].get("cpu.stat") == {"nr_periods": 40, "nr_throttled": 3, "throttled_time": 1500000}
              and lines[2].get("cpu.stat") == lines[1].get("cpu.stat"), ok and lines[1].get("cpu.stat"))
        check("cgroup v1 (%s): memory.events written absent once, the rest read" % what,
              ok and absent_of(lines, 1) == ["memory.events"] and "absent" not in lines[2]
              and "memory.events" not in lines[1] and lines[1].get("steal") == 7
              and len(lines[1].get("schedstat", {})) == 5, ok and [x.get("absent") for x in lines])
    proc, cgroup = tree(os.path.join(scratch, "v2_nested"), "v2_nested")
    lines = lines_of(g, proc, cgroup)
    ok = good(lines, 3)
    check("cgroup v2, nested: the container's own folder is read, not the mount's root",
          ok and stat_of(lines, 1).get("nr_throttled") == 3 and lines[1].get("memory.events", {}).get("max") == 2
          and start(lines).get("quota") == {"cpu.max": "3200000 100000"}, ok and lines[1].get("cpu.stat"))
    proc, cgroup = tree(os.path.join(scratch, "v2_outside", "a", "b"), "v2")
    put(os.path.join(proc, "self", "cgroup"), "0::/../../outside\n")
    put(os.path.join(scratch, "v2_outside", "a", "outside", "cpu.stat"), V2_STAT % (999, 999999))
    lines = lines_of(g, proc, cgroup)
    ok = good(lines, 3)
    check("a cgroup path that climbs out of the mount is not followed",
          ok and stat_of(lines, 1).get("nr_throttled") == 3, ok and lines[1].get("cpu.stat"))

    # 4. nothing at all: no cgroup, no /proc/pressure, no /proc/stat, none of the processes looked for
    proc, cgroup = tree(os.path.join(scratch, "bare"), "bare")
    lines = lines_of(g, proc, cgroup, n=3)
    ok = good(lines, 4)
    check("bare machine: no exception, the first line without a quota",
          ok and start(lines).get("quota") == {}
          and absent_of(lines, 0) == ["cpu.cfs_period_us", "cpu.cfs_quota_us", "cpu.max"], lines)
    wanted = sorted([os.path.join(proc, "pressure", n) for n in ("cpu", "memory", "io")]
                    + [os.path.join(proc, "stat"), "process engine", "process api_server", "process client",
                       "cpu.stat", "memory.events"])
    check("bare machine: every absent file and every role without a process is written",
          ok and absent_of(lines, 1) == wanted, ok and absent_of(lines, 1))
    check("bare machine: written once, and the lines go on",
          ok and "absent" not in lines[2] and "absent" not in lines[3]
          and all(sorted(x) == ["t", "took_ms"] for x in lines[2:]) and all("error" not in x for x in lines),
          ok and [sorted(x) for x in lines])
    nowhere = os.path.join(scratch, "nowhere", "proc")

    def back(k):
        if k == 2:
            os.makedirs(nowhere)
        if k == 3:
            os.rename(nowhere, nowhere + "_away")
    lines = lines_of(g, nowhere, os.path.join(scratch, "nowhere", "cgroup"), n=4, between=back)
    check("no /proc at all: no exception, the folder is written absent, once",
          good(lines, 5) and nowhere in lines[1].get("absent", {}) and "absent" not in lines[2], lines)
    check("a /proc that came back and is lost again is written absent again",
          good(lines, 5) and "absent" not in lines[3] and absent_of(lines, 4) == [nowhere], lines)

    # 5. files lost while the record runs, and back
    proc, cgroup = tree(os.path.join(scratch, "lost"), "v2")
    stat, events = os.path.join(cgroup, "cpu.stat"), os.path.join(cgroup, "memory.events")
    pressure, proc_stat = os.path.join(proc, "pressure", "io"), os.path.join(proc, "stat")

    def lose(k):
        if k == 1:
            for path in (stat, events, pressure, proc_stat):
                os.rename(path, path + ".away")
        if k == 3:
            for path in (stat, events, pressure, proc_stat):
                os.rename(path + ".away", path)
        if k == 5:
            os.rename(stat, stat + ".away")
            os.rename(pressure, pressure + ".away")
    lines = lines_of(g, proc, cgroup, n=7, between=lose)
    ok = good(lines, 8)
    check("files lost while it runs: written absent at that line, the other files still read",
          ok and absent_of(lines, 2) == sorted(["cpu.stat", "memory.events", pressure, proc_stat])
          and "cpu.stat" not in lines[2] and "steal" not in lines[2]
          and sorted(lines[2].get("pressure", {})) == ["cpu", "memory"]
          and len(lines[2].get("schedstat", {})) == 5 and "absent" not in lines[1], ok and lines[2])
    check("files lost: written once, not at the next line",
          ok and "absent" not in lines[3] and "cpu.stat" not in lines[3], ok and lines[3])
    check("files back: read again, nothing written absent",
          ok and all("absent" not in lines[k] and stat_of(lines, k).get("nr_throttled") == 3
                     and lines[k].get("steal") == 7 and len(lines[k].get("pressure", {})) == 3 for k in (4, 5)),
          ok and lines[4])
    check("files lost a second time are written absent again, once",
          ok and absent_of(lines, 6) == sorted(["cpu.stat", pressure]) and "absent" not in lines[7],
          ok and [x.get("absent") for x in lines])

    # 6. files that hold rubbish
    proc, cgroup = tree(os.path.join(scratch, "rubbish"), "v2")
    put(os.path.join(proc, "pressure", "cpu"), b"\xff\xfe rubbish \x00\x01")
    put(os.path.join(proc, "pressure", "memory"), "some avg10=x total=1\n")
    put(os.path.join(proc, "pressure", "io"), "")
    put(os.path.join(proc, "stat"), "")
    put(os.path.join(cgroup, "cpu.stat"), "not a counter file\n")
    put(os.path.join(cgroup, "memory.events"), "low many\n")
    put(os.path.join(cgroup, "cpu.max"), "\n")
    put(os.path.join(proc, "201", "schedstat"), "1 2\n")
    put(os.path.join(proc, "202", "stat"), "202 no bracket\n")
    put(os.path.join(proc, "self", "cgroup"), "rubbish\n\n0:\n::\n")
    lines = lines_of(g, proc, cgroup)
    ok = good(lines, 3)
    wanted = sorted([os.path.join(proc, "pressure", n) for n in ("cpu", "memory", "io")]
                    + [os.path.join(proc, "stat"), os.path.join(proc, "<pid>", "schedstat"), "cpu.stat",
                       "memory.events"])
    check("rubbish in the files: no exception, each one written as not understood, once",
          ok and absent_of(lines, 1) == wanted and "cpu.max" in lines[0].get("absent", {})
          and "absent" not in lines[2]
          and lines[1]["absent"]["cpu.stat"].startswith("not understood: not a counter file"),
          ok and lines[1].get("absent"))
    check("rubbish in the files: what can be read is read",
          ok and "pressure" not in lines[1]
          and sorted(lines[1].get("schedstat", {})) == ["101", "102", "202", "301"]
          and lines[1].get("processes", {}).get("202") == {"role": "engine", "ppid": None, "port": None}
          and "cpu.stat" not in lines[1] and "steal" not in lines[1], ok and lines[1])
    proc, cgroup = tree(os.path.join(scratch, "short_stat"), "v2")
    put(os.path.join(proc, "stat"), "cpu 1 2 3 4 5 6 7\n")

    def steal(k):
        if k in (2, 3):
            put(os.path.join(proc, "stat"), "cpu 1 2 3 4 5 6 7 8\n" if k == 2 else "cpu 1 2 3 4 5 6 7\n")
    lines = lines_of(g, proc, cgroup, n=4, between=steal)
    ok = good(lines, 5)
    check("a /proc/stat of seven columns has no steal column: its numbers are kept, steal written absent, once",
          ok and lines[1].get("cpu_ticks") == [1, 2, 3, 4, 5, 6, 7] and "steal" not in lines[1]
          and absent_of(lines, 1) == ["steal"] and "absent" not in lines[2], ok and lines[1])
    check("a steal column that came and is lost again is written absent again",
          ok and lines[3].get("steal") == 8 and "absent" not in lines[3] and "steal" not in lines[4]
          and absent_of(lines, 4) == ["steal"], ok and lines[3:])

    proc, cgroup = tree(os.path.join(scratch, "odd_stat"), "v2")
    put(os.path.join(proc, "stat"), "intr 5 6 7\ncpu  100 0 50 1000 5 0 3 7 0 0\n")
    lines = lines_of(g, proc, cgroup)
    ok = good(lines, 3)
    check("a /proc/stat that does not begin with the cpu line is not understood",
          ok and "cpu_ticks" not in lines[1] and "steal" not in lines[1]
          and absent_of(lines, 1) == [os.path.join(proc, "stat")] and "absent" not in lines[2], ok and lines[1])

    # 7. processes that come, go and change
    proc, cgroup = tree(os.path.join(scratch, "processes"), "v2")
    process(proc, "203", SERVER + ["8003"], 103)  # an engine just forked: still its API server's command line

    def change(k):
        if k == 1:
            os.rename(os.path.join(proc, "301"), os.path.join(proc, "away_301"))  # the client ended
            process(proc, "203", ENGINE, 103)  # the engine took its title
        if k == 2:
            process(proc, "302", CLIENT)  # the next level's client
            os.remove(os.path.join(proc, "202", "schedstat"))  # a schedstat that cannot be read, its process alive
        if k == 3:
            os.remove(os.path.join(proc, "302", "stat"))
            os.rename(os.path.join(proc, "302"), os.path.join(proc, "away_302"))
            process(proc, "303", CLIENT)
            os.remove(os.path.join(proc, "303", "stat"))
            put(os.path.join(proc, "202", "schedstat"), "1202 200 3\n")  # the schedstat is back
        if k == 4:
            os.rename(os.path.join(proc, "303"), os.path.join(proc, "away_303"))  # no client between two levels
            os.remove(os.path.join(proc, "202", "schedstat"))  # and lost again
    lines = lines_of(g, proc, cgroup, n=5, between=change)
    ok = good(lines, 6)
    check("a process that just forked is followed under its command line, then under its title",
          ok and lines[1].get("processes", {}).get("203") == {"role": "api_server", "ppid": 103, "port": "8003"}
          and lines[2].get("processes") == {"203": {"role": "engine", "ppid": 103, "port": None}},
          ok and lines[2].get("processes"))
    check("a process that ended is written gone, once, and its role absent",
          ok and lines[2].get("gone") == ["301"] and "301" not in lines[2].get("schedstat", {})
          and absent_of(lines, 2) == ["process client"] and "gone" not in lines[3], ok and lines[2])
    check("a new process is followed",
          ok and lines[3].get("processes") == {"302": {"role": "client", "ppid": 1, "port": None}}
          and lines[3].get("schedstat", {}).get("302") == [1302, 200, 3], ok and lines[3].get("processes"))
    check("a schedstat that cannot be read, its process alive: written absent once, the others read",
          ok and absent_of(lines, 3) == [os.path.join(proc, "<pid>", "schedstat")]
          and sorted(lines[3].get("schedstat", {})) == ["101", "102", "201", "203", "302"] and "gone" not in lines[3]
          and "absent" not in lines[4], ok and [x.get("absent") for x in lines])
    check("a process without its stat file is followed without its parent",
          ok and lines[4].get("processes") == {"303": {"role": "client", "ppid": None, "port": None}}
          and lines[4].get("gone") == ["302"], ok and lines[4])
    check("a role and a schedstat lost a second time are written absent again",
          ok and absent_of(lines, 5) == sorted(["process client", os.path.join(proc, "<pid>", "schedstat")])
          and lines[5].get("gone") == ["303"] and lines[4].get("schedstat", {}).get("202") == [1202, 200, 3],
          ok and lines[4:])
    proc, cgroup = tree(os.path.join(scratch, "scan"), "v2")

    def later(k):
        if k == 1:
            process(proc, "302", CLIENT)
            os.rename(os.path.join(proc, "301"), os.path.join(proc, "away_301"))
    lines = lines_of(g, proc, cgroup, n=6, scan_every=4, between=later)
    ok = good(lines, 7)
    check("between two looks at the processes: one that ended is written gone at once",
          ok and lines[2].get("gone") == ["301"] and "301" not in lines[2].get("schedstat", {})
          and all("processes" not in lines[k] for k in (2, 3, 4)) and "gone" not in lines[3], ok and lines[2:5])
    check("the processes are looked for again every scan_every lines",
          ok and lines[5].get("processes") == {"302": {"role": "client", "ppid": 1, "port": None}}
          and "302" in lines[5].get("schedstat", {}) and "302" not in lines[4].get("schedstat", {})
          and "processes" not in lines[6], ok and lines[5])

    # 8. a line that cannot be gathered, a line that cannot be written
    class Broken:
        def start(self, interval):
            raise RuntimeError("planted at the start")

        def sample(self):
            raise RuntimeError("planted")

    class Sink:
        def __init__(self, fail=False):
            self.calls, self.fail = [], fail

        def write(self, text):
            if self.fail:
                raise OSError("disk full")
            self.calls.append(text)

        def flush(self):
            self.calls.append("flush")
    line = attempt(g._line, Broken())
    check("a line that cannot be gathered is written as an error, not raised",
          isinstance(line, dict) and line.get("error") == "RuntimeError: planted"
          and isinstance(line.get("t"), float), line)
    line = attempt(g._line, Broken(), 1.0)
    check("a first line that cannot be gathered is written as an error too",
          isinstance(line, dict) and line.get("error") == "RuntimeError: planted at the start"
          and isinstance(line.get("t"), float), line)
    recorder = attempt(g.Recorder, proc, cgroup)
    first, then = attempt(g._line, recorder, 0.5), attempt(g._line, recorder)
    check("the same function gathers the first line, then the others",
          isinstance(first, dict) and first.get("start", {}).get("interval_s") == 0.5 and "took_ms" not in first
          and isinstance(then, dict) and "start" not in then and "took_ms" in then and "cpu.stat" in then, first, then)
    sink = Sink()
    r = attempt(g._write, sink, {"t": 1.5, "x": [1]})
    check("each line is one JSON line, flushed at once",
          r is None and sink.calls == ['{"t": 1.5, "x": [1]}\n', "flush"], sink.calls)
    check("a line that cannot be written does not stop the record",
          attempt(g._write, Sink(fail=True), {"t": 1.5}) is None)
    turns = [attempt(g.next_turn, k, elapsed, interval) for k, elapsed, interval in (
        (0, 0.0005, 1.0), (1, 1.002, 1.0), (1, 1.999, 1.0), (4, 4.3, 1.0), (7, 3.0, 0.5))]
    check("the next line comes at the next turn", turns == [1, 2, 2, 5, 8], turns)
    turns = [attempt(g.next_turn, k, elapsed, interval) for k, elapsed, interval in (
        (1, 3.7, 1.0), (2, 60.2, 1.0), (3, 2.26, 0.5))]
    check("a line that came late skips the turns it missed, without a burst", turns == [4, 61, 5], turns)

    # 9. the record as a program, on the fabricated container
    proc, cgroup = tree(os.path.join(scratch, "program"), "v2")
    where = ["--proc", proc, "--cgroup", cgroup]
    out = os.path.join(scratch, "program.jsonl")
    began = time.time()
    rc, printed = program(script, [out, "0.1"] + where + ["--samples", "3"])
    lines = read_record(out)
    ok = good(lines, 5)
    check("program: exit code 0, the first line, three lines and the last line, all JSON",
          rc == 0 and ok and "start" in lines[0] and all("cpu.stat" in x and "schedstat" in x for x in lines[1:])
          and "end" not in lines[3] and printed == "", rc, printed, lines if not ok else None)
    check("program: the last line says why it ended",
          ok and lines[4].get("end") == "samples", ok and lines[4].get("end"))
    check("program: the processes are looked for every 5 s (every 50 lines at 0.1 s)",
          ok and start(lines).get("scan_every_lines") == 50 and start(lines).get("interval_s") == 0.1,
          ok and start(lines))
    check("program: the lines are an interval apart, on the clock of the launcher",
          ok and 0.28 <= lines[4]["t"] - lines[1]["t"] < 2.0 and began <= lines[0]["t"] <= lines[4]["t"] <= time.time()
          and all(a["t"] <= b["t"] for a, b in zip(lines, lines[1:])), ok and [x["t"] for x in lines])
    rc, printed = program(script, [out, "0.02"] + where + ["--samples", "1"])
    again = read_record(out)
    check("program: a second record on the same file is added after the first",
          rc == 0 and ok and good(again, 8) and again[:5] == lines and "start" in again[5]
          and again[7].get("end") == "samples", rc, good(again, 8))
    out = os.path.join(scratch, "sigterm.jsonl")
    rc, printed = program(script, [out, "30"] + where, sig=signal.SIGTERM, wait_lines=2)
    lines = read_record(out)
    ok = good(lines, 3)
    check("program: on SIGTERM it writes its last line and exits with 0, at once",
          rc == 0 and ok and lines[2].get("end") == "SIGTERM" and "cpu.stat" in lines[2] and printed == "",
          rc, printed, lines if not ok else None)
    check("program: at an interval over 5 s the processes are looked for at every line",
          ok and start(lines).get("scan_every_lines") == 1, ok and start(lines))
    out = os.path.join(scratch, "sigint.jsonl")
    rc, printed = program(script, [out, "30"] + where, sig=signal.SIGINT, wait_lines=2)
    lines = read_record(out)
    check("program: the same on SIGINT",
          rc == 0 and good(lines, 3) and lines[2].get("end") == "SIGINT" and printed == "", rc, printed)
    proc, cgroup = tree(os.path.join(scratch, "program_bare"), "bare")
    out = os.path.join(scratch, "program_bare.jsonl")
    rc, printed = program(script, [out, "0.02", "--proc", proc, "--cgroup", cgroup, "--samples", "3"])
    lines = read_record(out)
    check("program on the bare machine: exit code 0, every line written, no error",
          rc == 0 and good(lines, 5) and all("error" not in x for x in lines) and "absent" in lines[1]
          and all("absent" not in x for x in lines[2:]) and lines[4].get("end") == "samples" and printed == "",
          rc, printed, lines)
    out = os.path.join(scratch, "pc.jsonl")
    rc, printed = program(script, [out, "0.02", "--samples", "2"])
    lines = read_record(out)
    check("program on this PC's own /proc and /sys/fs/cgroup: exit code 0, every line written, no error",
          rc == 0 and good(lines, 4) and all("error" not in x for x in lines) and start(lines).get("proc") == "/proc"
          and lines[3].get("end") == "samples" and all("absent" not in x for x in lines[2:]) and printed == "",
          rc, printed, lines)
    rc, printed = program(script, [os.path.join(scratch, "no_such_folder", "x.jsonl"), "0.02", "--samples", "1"])
    check("program: an output file that cannot be written: exit code 2, one line, no traceback",
          rc == 2 and printed.startswith("cannot write ") and "Traceback" not in printed
          and printed.count("\n") == 1, rc, printed)
    out = os.path.join(scratch, "refused.jsonl")
    none = ["--samples", "0"]  # were a defect to let the call through, it would end at once
    cases = (("no argument", []), ("no interval", [out] + none), ("an interval of 0", [out, "0"] + none),
             ("a negative interval", [out, "-1"] + none), ("an interval under 0.01 s", [out, "0.005"] + none),
             ("an interval over an hour", [out, "3601"] + none),
             ("an interval that is not a number", [out, "x"] + none),
             ("an interval that is nan", [out, "nan"] + none),
             ("an option without its value", [out, "0.02"] + none + ["--proc"]),
             ("a negative number of lines", [out, "0.02", "--samples", "-1"]),
             ("a number of lines that is not a number", [out, "0.02", "--samples", "x"]),
             ("one argument too many", [out, "0.02", "2"] + none))
    for (name, _), (rc, printed) in zip(cases, mains(script, [argv for _, argv in cases])):
        check("program: refused with exit code 2: %s" % name, rc == 2 and printed.startswith("usage: ")
              and printed.count("\n") == 1, rc, printed)
    check("program: a refused call writes no file", not os.path.exists(out))
    out = os.path.join(scratch, "edges.jsonl")
    got = mains(script, [[out, "0.01"] + none, [out, "3600"] + none])
    lines = read_record(out)
    check("program: an interval of 0.01 s, of an hour, and no line asked are accepted",
          [rc for rc, _ in got] == [0, 0] and good(lines, 4) and [x.get("end") for x in lines] == [None, "samples"] * 2
          and [start(lines[k:]).get("interval_s") for k in (0, 2)] == [0.01, 3600.0], got, lines)

    # 10. the function of the freeze program: the rise of the throttling between two instants
    def record_file(name, rows):
        path = os.path.join(scratch, name)
        with open(path, "w") as f:
            for row in rows:
                f.write(row if isinstance(row, str) else json.dumps(row) + "\n")
        return path

    def rise(r, *keys):
        return tuple(r.get(k) for k in keys) if isinstance(r, dict) else r
    v2 = record_file("rise_v2.jsonl", [{"t": 98.5, "start": {"quota": {}}}] + [
        {"t": 99.0 + k, "cpu.stat": {"nr_periods": 10 * k, "nr_throttled": k * k, "throttled_usec": 1000 * k * k}}
        for k in range(12)])
    r = attempt(g.throttle_rise, v2, 100.5, 105.5)
    check("rise: from the last line at or before t0 to the first at or after t1",
          r == {"nr_throttled": 48, "throttled_usec": 48000, "throttled_time": None, "t_before": 100.0,
                "t_after": 106.0, "covers": True, "absent": None}, r)
    r = attempt(g.throttle_rise, v2, 100.0, 105.0)
    check("rise: a line exactly at t0 and one exactly at t1 are the ones taken",
          rise(r, "nr_throttled", "t_before", "t_after", "covers") == (35, 100.0, 105.0, True), r)
    v1 = record_file("rise_v1.jsonl", [
        {"t": 99.0 + k, "cpu.stat": {"nr_periods": 10 * k, "nr_throttled": 2 * k, "throttled_time": 5000000 * k}}
        for k in range(12)])
    r = attempt(g.throttle_rise, v1, 100.5, 105.5)
    check("rise: cgroup v1 gives throttled_time, no throttled_usec",
          r == {"nr_throttled": 12, "throttled_usec": None, "throttled_time": 30000000, "t_before": 100.0,
                "t_after": 106.0, "covers": True, "absent": None}, r)
    r = attempt(g.throttle_rise, v2, 50.0, 101.5)
    check("rise: a window that starts before the record: from its first line, and it says so",
          rise(r, "nr_throttled", "t_before", "t_after", "covers", "absent") == (9, 99.0, 102.0, False, None), r)
    r = attempt(g.throttle_rise, v2, 107.5, 500.0)
    check("rise: a window that ends after the record: to its last line, and it says so",
          rise(r, "nr_throttled", "t_before", "t_after", "covers", "absent") == (121 - 64, 107.0, 110.0, False, None),
          r)
    none = {"nr_throttled": None, "throttled_usec": None, "throttled_time": None, "t_before": None,
            "t_after": None, "covers": False}
    r = attempt(g.throttle_rise, os.path.join(scratch, "no_such_record.jsonl"), 100.0, 105.0)
    check("rise: no record's file: nothing raised, said absent",
          r == dict(none, absent="the record cannot be read: FileNotFoundError"), r)
    r = attempt(g.throttle_rise, record_file("rise_empty.jsonl", []), 100.0, 105.0)
    check("rise: an empty record: said absent", r == dict(none, absent="the record has no line with cpu.stat"), r)
    r = attempt(g.throttle_rise, record_file("rise_no_stat.jsonl", [
        {"t": 99.0 + k, "pressure": {}, "absent": {"cpu.stat": "not found"}} for k in range(12)]), 100.0, 105.0)
    check("rise: a record without cpu.stat (the file was absent): said absent",
          r == dict(none, absent="the record has no line with cpu.stat"), r)
    r = attempt(g.throttle_rise, record_file("rise_other_keys.jsonl", [
        {"t": 99.0 + k, "cpu.stat": {"usage_usec": 5 * k}} for k in range(12)]), 100.0, 105.0)
    check("rise: a cpu.stat without the throttling counters: said absent",
          rise(r, "absent", "nr_throttled", "covers")
          == ("cpu.stat holds none of nr_throttled, throttled_usec, throttled_time", None, True), r)
    cut = record_file("rise_cut.jsonl", [
        "rubbish\n", "[1, 2]\n", "3\n", json.dumps({"t": "x", "cpu.stat": {"nr_throttled": 500}}) + "\n",
        json.dumps({"t": 99.5, "cpu.stat": "absent"}) + "\n", {"t": 99.6, "error": "RuntimeError: x"},
        {"t": 100.0, "cpu.stat": {"nr_throttled": 4, "throttled_usec": 40}}, "\n", {"t": 101.0, "pressure": {}},
        {"t": 106.0, "cpu.stat": {"nr_throttled": 9, "throttled_usec": 95}},
        '{"t": 107.0, "cpu.stat": {"nr_throttled": 50, "thro'])
    r = attempt(g.throttle_rise, cut, 100.5, 105.5)
    check("rise: lines that are rubbish, of another kind, or cut short are passed",
          r == {"nr_throttled": 5, "throttled_usec": 55, "throttled_time": None, "t_before": 100.0, "t_after": 106.0,
                "covers": True, "absent": None}, r)
    r = attempt(g.throttle_rise, record_file("rise_one_side.jsonl", [
        {"t": 100.0, "cpu.stat": {"nr_throttled": 4}},
        {"t": 106.0, "cpu.stat": {"nr_throttled": 9, "throttled_usec": 95}}]), 100.5, 105.5)
    check("rise: a counter held by one of the two lines only has no rise",
          rise(r, "nr_throttled", "throttled_usec", "absent") == (5, None, None), r)
    for name, t0, t1 in (("t0 after t1", 105.5, 100.5), ("instants that are not numbers", None, "x")):
        r = attempt(g.throttle_rise, v2, t0, t1)
        check("rise: %s: nothing raised" % name,
              isinstance(r, dict) and sorted(r) == sorted(dict(none, absent=None)), r)
    proc, cgroup = tree(os.path.join(scratch, "rise_live"), "v2")

    def throttle(k):
        put(os.path.join(cgroup, "cpu.stat"), V2_STAT % (3 + 2 * k, 1500 + 700 * k))
    lines = lines_of(g, proc, cgroup, n=4, between=throttle)
    if good(lines, 5):
        r = attempt(g.throttle_rise, record_file("rise_live.jsonl", lines), lines[1]["t"], lines[4]["t"])
    else:
        r = lines
    check("rise: read in a record the Recorder wrote",
          rise(r, "nr_throttled", "throttled_usec", "covers", "absent") == (6, 2100, True, None), r)

    def said(path, t0, t1):
        return attempt(g.describe_rise, attempt(g.throttle_rise, path, t0, t1))
    check("describe_rise(): one line for the log",
          said(v2, 100.5, 105.5) == "throttling: nr_throttled +48, throttled_usec +48000"
          and said(v1, 100.5, 105.5) == "throttling: nr_throttled +12, throttled_time +30000000"
          and said(v2, 50.0, 101.5) == "throttling: nr_throttled +9, throttled_usec +9000 (the record does not cover "
                                       "the whole window)"
          and said(cut + ".missing", 1.0, 2.0) == "throttling: not read (the record cannot be read: "
                                                  "FileNotFoundError)", said(v2, 100.5, 105.5))

    # 11. the module
    check("machine_state.py has no effect at import", no_effect_at_import(script) == [], no_effect_at_import(script))
    return checks


S4, S8, S12, S16, S20 = " " * 4, " " * 8, " " * 12, " " * 16, " " * 20
NOT_UNDERSTOOD = "\"not understood: %s\" % text[:120].strip()"
# each one: (what the defect is, the text of machine_state.py to change, its replacement)
PLANTS = [
    ("a file of /proc that is absent stops the line",
     S8 + "except (OSError, ValueError) as e:\n" + S12 + "self._miss(line, name, type(e).__name__)\n" + S12
     + "return None",
     S8 + "except ZeroDivisionError as e:\n" + S12 + "self._miss(line, name, type(e).__name__)\n" + S12
     + "return None"),
    ("a file of /proc that holds rubbish stops the line",
     S8 + "except (ValueError, IndexError):\n" + S12 + "self._miss(line, name, " + NOT_UNDERSTOOD + ")",
     S8 + "except ZeroDivisionError:\n" + S12 + "self._miss(line, name, " + NOT_UNDERSTOOD + ")"),
    ("a cgroup file that is absent stops the line",
     S12 + "except (OSError, ValueError):\n" + S16 + "continue\n" + S12 + "try:\n" + S16 + "value = parse(text)",
     S12 + "except ZeroDivisionError:\n" + S16 + "continue\n" + S12 + "try:\n" + S16 + "value = parse(text)"),
    ("a cgroup file that holds rubbish stops the line",
     S12 + "except (ValueError, IndexError):\n" + S16 + "why = " + NOT_UNDERSTOOD + "\n" + S16 + "continue",
     S12 + "except ZeroDivisionError:\n" + S16 + "why = " + NOT_UNDERSTOOD + "\n" + S16 + "continue"),
    ("no /proc stops the line",
     S8 + "except OSError as e:\n" + S12 + "self._miss(line, self.proc, type(e).__name__)",
     S8 + "except ZeroDivisionError as e:\n" + S12 + "self._miss(line, self.proc, type(e).__name__)"),
    ("a process without a command line stops the line",
     S12 + "except OSError:\n" + S16 + "continue  # it ended meanwhile",
     S12 + "except ZeroDivisionError:\n" + S16 + "continue  # it ended meanwhile"),
    ("a process without its stat file stops the line",
     S8 + "except (OSError, ValueError, IndexError):\n" + S12 + "return None",
     S8 + "except ZeroDivisionError:\n" + S12 + "return None"),
    ("a schedstat that cannot be read stops the line",
     S12 + "except (OSError, ValueError) as e:\n" + S16 + "if os.path.isdir(",
     S12 + "except ZeroDivisionError as e:\n" + S16 + "if os.path.isdir("),
    ("no /proc/self/cgroup stops the record",
     S4 + "except (OSError, ValueError):\n" + S8 + "lines = []",
     S4 + "except ZeroDivisionError:\n" + S8 + "lines = []"),
    ("an absent file is written at every line", S8 + "if name not in self.absent:\n", S8 + "if True:\n"),
    ("an absent file is never written", S12 + "line.setdefault(\"absent\", {})[name] = why\n", S12 + "pass\n"),
    ("a /proc file lost a second time is not written again",
     S8 + "self.absent.discard(name)\n" + S8 + "return value\n\n" + S4 + "def _cgroup",
     S8 + "return value\n\n" + S4 + "def _cgroup"),
    ("a cgroup file lost a second time is not written again",
     S12 + "self.absent.discard(name)\n" + S12 + "return value\n", S12 + "return value\n"),
    ("a /proc that came back and is lost again is not written again",
     S8 + "else:\n" + S12 + "self.absent.discard(self.proc)\n", ""),
    ("a blank line in a pressure file is not understood", S8 + "if not parts:\n" + S12 + "continue\n", ""),
    ("a whole number of a pressure file is read as a decimal", "(float(v) if \".\" in v else int(v))", "float(v)"),
    ("any controller's line names the cgroup's folder",
     S8 + "elif \"cpu\" in parts[1].split(\",\"):", S8 + "else:"),
    ("without a pace given, the processes are looked for every two lines",
     "def __init__(self, proc=PROC, cgroup=CGROUP, scan_every=1):",
     "def __init__(self, proc=PROC, cgroup=CGROUP, scan_every=2):"),
    ("a cpu line of seven columns is read as having a steal column",
     S12 + "if len(ticks) > STEAL_COLUMN:", S12 + "if len(ticks) >= STEAL_COLUMN:"),
    ("a steal column lost a second time is not written again", S16 + "self.absent.discard(\"steal\")\n", ""),
    ("a schedstat lost a second time is not written again",
     S12 + "if not missed:\n" + S16 + "self.absent.discard(name)\n", ""),
    ("the lines are counted two by two", S8 + "self.lines += 1", S8 + "self.lines += 2"),
    ("the time of a line is written in seconds",
     "round((time.perf_counter() - began) * 1000, 3)", "round(time.perf_counter() - began, 3)"),
    ("the time of a line is counted wrong",
     "round((time.perf_counter() - began) * 1000, 3)", "round((time.perf_counter() + began) * 1000, 3)"),
    ("the kernel is not written", "\"kernel\": os.uname().release if hasattr(os, \"uname\") else None,",
     "\"kernel\": None,"),
    ("an interval of 0.01 s is refused", "not 0.01 <= interval <= 3600", "not 0.01 < interval <= 3600"),
    ("an interval of an hour is refused", "not 0.01 <= interval <= 3600", "not 0.01 <= interval < 3600"),
    ("no line asked is refused", " or (samples is not None and samples < 0):",
     " or (samples is not None and samples < 1):"),
    ("every wait lasts a second at least",
     S12 + "stop.wait(max(0.0, began + k * interval - time.monotonic()))",
     S12 + "stop.wait(max(1.0, began + k * interval - time.monotonic()))"),
    ("a role found again is still held absent",
     S16 + "self.absent.discard(\"process \" + role)\n", S16 + "pass\n"),
    ("the steal column is the one before", "STEAL_COLUMN = 7", "STEAL_COLUMN = 6"),
    ("the steal column is the one after", "STEAL_COLUMN = 7", "STEAL_COLUMN = 8"),
    ("a short cpu line stops the line", S12 + "if len(ticks) > STEAL_COLUMN:", S12 + "if True:"),
    ("an empty pressure file is read as a pressure",
     S4 + "if not out:\n" + S8 + "raise ValueError(\"empty\")\n" + S4 + "return out\n\n\ndef parse_cpu_ticks",
     S4 + "return out\n\n\ndef parse_cpu_ticks"),
    ("any first line of /proc/stat is read as the cpu line",
     S4 + "if not parts or parts[0] != \"cpu\" or len(parts) < 2:", S4 + "if not parts or len(parts) < 2:"),
    ("a command line that is not UTF-8 stops the line",
     "argv = [a.decode(errors=\"replace\") for a in raw.split(b\"\\0\") if a]",
     "argv = [a.decode() for a in raw.split(b\"\\0\") if a]"),
    ("a schedstat lost for one process is written at every line",
     S12 + "if not missed:\n" + S16 + "self.absent.discard(name)",
     S12 + "if True:\n" + S16 + "self.absent.discard(name)"),
    ("a line that came late runs its missed turns in a burst",
     S4 + "return max(k + 1, int(elapsed / interval) + 1)", S4 + "return k + 1"),
    ("the next line can come at once", S4 + "return max(k + 1, int(elapsed / interval) + 1)",
     S4 + "return max(k + 1, int(elapsed / interval))"),
    ("the engine is not known by its title",
     S4 + "if any(\"EngineCore\" in a for a in argv):", S4 + "if any(\"EngineCor3\" in a for a in argv):"),
    ("the client is not known", S4 + "if (\"bench\", \"serve\") in pairs:", S4 + "if (\"serve\", \"bench\") in pairs:"),
    ("any command with serve is an API server",
     "os.path.basename(a) == \"vllm\" and b == \"serve\"", "b == \"serve\""),
    ("a shell that names vllm bench serve is the client", S4 + "if (\"bench\", \"serve\") in pairs:",
     S4 + "if (\"bench\", \"serve\") in pairs or any(\"bench serve\" in a for a in argv):"),
    ("the API server is not known by its command",
     S4 + "if any(os.path.basename(a) == \"vllm\" and b == \"serve\" for a, b in pairs) or ", S4 + "if "),
    ("the processes are looked for once only",
     S8 + "if self.lines % self.scan_every == 0:", S8 + "if self.lines == 0:"),
    ("the program looks for the processes every 50 s", "SCAN_EVERY_S = 5.0", "SCAN_EVERY_S = 50.0"),
    ("the program looks for the processes at every line",
     "scan_every=round(SCAN_EVERY_S / interval))", "scan_every=1)"),
    ("the program forgets the interval in its pace of looking",
     "scan_every=round(SCAN_EVERY_S / interval))", "scan_every=round(SCAN_EVERY_S))"),
    ("the processes are looked for at every line", S8 + "if self.lines % self.scan_every == 0:", S8 + "if True:"),
    ("a process that ended is still followed",
     S16 + "else:  # the process ended\n" + S20 + "del self.followed[pid]\n", S16 + "else:  # the process ended\n"),
    ("a process that ended is not written gone at the next look",
     S8 + "if gone:\n" + S12 + "line.setdefault(\"gone\", []).extend(gone)\n", ""),
    ("a change of role is not written",
     S12 + "if self.followed.get(pid) != role:", S12 + "if pid not in self.followed:"),
    ("the port is not read",
     "\"port\": argv[argv.index(\"--port\") + 1] if \"--port\" in argv[:-1] else None}", "\"port\": None}"),
    ("the old cgroup's cpu.stat is not looked for",
     "\"cpu.stat\": dirs[\"v2\"] + dirs[\"v1_cpu\"]", "\"cpu.stat\": dirs[\"v2\"]"),
    ("the old cgroup's folder named cpu is not looked for",
     S4 + "v1_cpu += [os.path.join(cgroup, \"cpu,cpuacct\"), os.path.join(cgroup, \"cpu\")]",
     S4 + "v1_cpu += [os.path.join(cgroup, \"cpu,cpuacct\")]"),
    ("the mount's root is read before the container's own folder",
     S4 + "v2.append(cgroup)\n", S4 + "v2.insert(0, cgroup)\n"),
    ("the old cgroup's own folder is not looked for",
     S12 + "v1_cpu += [os.path.join(cgroup, parts[1], rel), os.path.join(cgroup, \"cpu\", rel)]", S12 + "pass"),
    ("a cgroup path that climbs out is followed",
     S8 + "if not rel or \"..\" in rel.split(\"/\"):", S8 + "if not rel:"),
    ("the old quota is not read",
     S12 + "for name in (\"cpu.cfs_quota_us\", \"cpu.cfs_period_us\"):", S12 + "for name in ():"),
    ("the quota is not read", S8 + "value = self._cgroup(line, \"cpu.max\", parse_text)", S8 + "value = None"),
    ("memory.events is not read",
     S8 + "for name in (\"cpu.stat\", \"memory.events\"):", S8 + "for name in (\"cpu.stat\",):"),
    ("the pressure of io is not read", "PRESSURE = (\"cpu\", \"memory\", \"io\")", "PRESSURE = (\"cpu\", \"memory\")"),
    ("a line that cannot be gathered stops the record",
     S4 + "except Exception as e:  # noqa: BLE001  (nothing stops the record)",
     S4 + "except ZeroDivisionError as e:  # noqa: BLE001  (nothing stops the record)"),
    ("the first line is gathered as any other line",
     S8 + "return recorder.sample() if interval is None else recorder.start(interval)",
     S8 + "return recorder.sample()"),
    ("the first line is written without its guard",
     S8 + "_write(out, _line(recorder, interval))", S8 + "_write(out, recorder.sample())"),
    ("a line that cannot be written stops the record",
     S4 + "except (OSError, ValueError, TypeError):\n" + S8 + "pass  # a line lost",
     S4 + "except ZeroDivisionError:\n" + S8 + "pass  # a line lost"),
    ("the lines are not flushed", S8 + "out.flush()\n", ""),
    ("SIGTERM is not caught", S4 + "signal.signal(signal.SIGTERM, on_signal)\n", ""),
    ("SIGINT is not caught", S4 + "signal.signal(signal.SIGINT, on_signal)\n", ""),
    ("a signal is only seen at the next line",
     S12 + "stop.wait(max(0.0, began + k * interval - time.monotonic()))",
     S12 + "time.sleep(max(0.0, began + k * interval - time.monotonic()))"),
    ("no wait between two lines",
     S12 + "stop.wait(max(0.0, began + k * interval - time.monotonic()))", S12 + "stop.wait(0.0)"),
    ("no last line",
     S8 + "last = _line(recorder)\n" + S8 + "last[\"end\"] = ended[0] if ended else \"samples\"\n" + S8
     + "_write(out, last)\n", ""),
    ("the last line does not say why", S8 + "last[\"end\"] = ended[0] if ended else \"samples\"\n", ""),
    ("the record replaces the file", S8 + "out = open(out_path, \"a\")", S8 + "out = open(out_path, \"w\")"),
    ("an output file that cannot be written raises",
     S4 + "except OSError as e:\n" + S8 + "print(\"cannot write",
     S4 + "except ZeroDivisionError as e:\n" + S8 + "print(\"cannot write"),
    ("any interval passes",
     S4 + "if interval is None or not 0.01 <= interval <= 3600 or (samples is not None and samples < 0):",
     S4 + "if interval is None:"),
    ("an interval under 0.01 s passes", "not 0.01 <= interval <= 3600", "not 0.0 < interval <= 3600"),
    ("an interval over an hour passes", "not 0.01 <= interval <= 3600", "not 0.01 <= interval"),
    ("a negative number of lines passes", " or (samples is not None and samples < 0):", ":"),
    ("rise: from the first line before t0",
     S8 + "first = before[-1] if before else samples[0]", S8 + "first = before[0] if before else samples[0]"),
    ("rise: to the last line after t1",
     S8 + "last = after[0] if after else samples[-1]", S8 + "last = after[-1] if after else samples[-1]"),
    ("rise: a line exactly at t0 is not taken",
     S8 + "before = [s for s in samples if s[0] <= t0]", S8 + "before = [s for s in samples if s[0] < t0]"),
    ("rise: a line exactly at t1 is not taken",
     S8 + "after = [s for s in samples if s[0] >= t1]", S8 + "after = [s for s in samples if s[0] > t1]"),
    ("rise: the fall, not the rise", S16 + "out[key] = b - a", S16 + "out[key] = a - b"),
    ("rise: a window not covered is said covered", "covers=bool(before and after))", "covers=True)"),
    ("rise: a window not covered gives nothing",
     S8 + "first = before[-1] if before else samples[0]\n" + S8 + "last = after[0] if after else samples[-1]\n",
     S8 + "first, last = before[-1], after[0]\n"),
    ("rise: a record that cannot be read raises",
     S4 + "except Exception as e:  # noqa: BLE001  (a side record must never stop the freeze program)",
     S4 + "except ZeroDivisionError as e:  # noqa: BLE001  (a side record must never stop the freeze program)"),
    ("rise: a line cut short stops the reading",
     S16 + "except ValueError:\n" + S20 + "continue  # a line cut short",
     S16 + "except ZeroDivisionError:\n" + S20 + "continue  # a line cut short"),
    ("rise: a line of another kind is read",
     S16 + "if isinstance(row, dict) and isinstance(row.get(\"cpu.stat\"), dict) \\\n" + S20 + S4
     + "and isinstance(row.get(\"t\"), (int, float)):",
     S16 + "if isinstance(row, dict) and \"cpu.stat\" in row:"),
    ("rise: throttled_time is not read",
     "THROTTLE_KEYS = (\"nr_throttled\", \"throttled_usec\", \"throttled_time\")",
     "THROTTLE_KEYS = (\"nr_throttled\", \"throttled_usec\")"),
    ("rise: no counter at all is not said",
     S8 + "if all(out[k] is None for k in THROTTLE_KEYS):", S8 + "if False:"),
]


def plants_wrong():
    """The planted defects that cannot be run as written: a place not found exactly once, no change, or no longer
    Python (such a defect would crash, and a crash must not pass for a defect seen)."""
    with open(os.path.join(HERE, "machine_state.py"), encoding="utf-8") as f:
        src = f.read()
    wrong = []
    for label, old, new in PLANTS:
        if src.count(old) != 1 or old == new:
            wrong.append("%s: its place is found %d times" % (label, src.count(old)))
            continue
        try:
            compile(src.replace(old, new), "planted", "exec")
        except SyntaxError as e:
            wrong.append("%s: %s" % (label, e))
    return wrong


def planted(old, new, folder):
    """machine_state.py with one defect: its module, and its file (to run as a program)."""
    path = os.path.join(HERE, "machine_state.py")
    with open(path, encoding="utf-8") as f:
        src = f.read()
    os.makedirs(folder)
    script = os.path.join(folder, "machine_state.py")
    with open(script, "w", encoding="utf-8") as f:
        f.write(src.replace(old, new))
    mod = types.ModuleType("machine_state_planted")
    mod.__file__ = script
    exec(compile(src.replace(old, new), script, "exec"), mod.__dict__)
    return mod, script


def main(argv):
    if len(argv) != 1 or not os.path.isdir(argv[0]) or os.listdir(argv[0]):
        print("usage: python3 -I -B test_machine_state.py <empty scratch folder>")
        return 2
    if plants_wrong():
        print("planted defects that cannot be run:\n  " + "\n  ".join(plants_wrong()))
        return 2
    base = suite(machine_state, os.path.join(HERE, "machine_state.py"), os.path.join(argv[0], "base"))
    assert len({c[0] for c in base}) == len(base), "two checks have the same name"
    for c in base:
        details = "" if c[1] else "  " + " ".join(str(x)[:600] for x in c[2:])
        print("%-6s %s%s" % ("ok" if c[1] else "FAILED", c[0], details))
    failed = [c[0] for c in base if not c[1]]
    held = {c[0] for c in base if c[1]}
    print("\nchecks: %d, failed: %d" % (len(base), len(failed)))
    missed = []
    for k, (label, old, new) in enumerate(PLANTS):
        try:
            mod, script = planted(old, new, os.path.join(argv[0], "plant_%02d_code" % k))
            results = suite(mod, script, os.path.join(argv[0], "plant_%02d" % k))
            seen = [c[0] for c in results if not c[1] and c[0] in held]
        except Exception as e:  # noqa: BLE001  (a crash also shows the defect)
            seen = ["crash: %s" % type(e).__name__]
        print("%-6s planted defect: %s%s" % ("seen" if seen else "MISSED", label,
                                             " (%d checks fail, first: %s)" % (len(seen), seen[0]) if seen else ""))
        if not seen:
            missed.append(label)
    print("\nplanted defects: %d, seen: %d, missed: %d" % (len(PLANTS), len(PLANTS) - len(missed), len(missed)))
    return 0 if not failed and not missed else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
