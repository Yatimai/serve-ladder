"""serve-ladder step 4: the record of the machine's state.

If a freeze comes back (freeze4.py), this record tells what was stopping the programs. It is a program of its own,
started beside the servers like the GPU sampler, never inside the client:

    python3 machine_state.py <output file> <interval s>

It appends one JSON line to the output file at each interval, flushed at once. Nothing is judged here.

The first line: {"t", "start": {"interval_s", "scan_every_lines", "pid", "proc", "cgroup", "kernel",
"clock_ticks_per_s", "quota"}}. "quota" is the container's processor quota, read once: {"cpu.max": "<quota>
<period>"} (cgroup v2), or {"cpu.cfs_quota_us", "cpu.cfs_period_us"} (cgroup v1, which Modal's gVisor sandbox
showed in November 2026).

Each following line, "t" being time.time() as in the launcher's levels (t0, t1):
  "pressure"       /proc/pressure/cpu, memory and io: {"cpu": {"some": {"avg10", "avg60", "avg300", "total"}, ...}};
  "steal"          the steal column of the first line of /proc/stat (clock ticks), and "cpu_ticks", that whole line;
  "schedstat"      {pid: [ns on a processor, ns waiting for one, time slices]} from /proc/<pid>/schedstat (the
                   numbers of the process's main thread) for each process whose command line names a vLLM engine
                   (EngineCore), an API server (vllm serve) or the client (vllm bench serve);
  "processes"      {pid: {"role": "engine" | "api_server" | "client", "ppid", "port"}}: written when such a process
                   is found or changes role (an engine's parent is its API server, whose line gives the port);
                   the processes are looked for every SCAN_EVERY_S seconds (every "scan_every_lines" lines);
                   "gone": the pids that ended;
  "cpu.stat"       the container's cpu.stat: nr_periods, nr_throttled, and throttled_usec (cgroup v2) or
                   throttled_time (cgroup v1, in ns);
  "memory.events"  the container's memory.events (cgroup v2 only);
  "absent"         {file: why}: a file that cannot be read, or whose content is not understood, is written here
                   once, when it is first missed (again if it comes back and is lost again), and stops nothing;
                   a role without a process is written the same way;
  "took_ms"        the time this line took to gather.
On SIGTERM (or SIGINT) it writes one last line, with "end", and exits with 0. A line that could not be gathered is
written as {"t", "error"} and the record goes on.

For the freeze program, after each level: throttle_rise(<output file>, t0, t1) gives the rise of nr_throttled and
of throttled_usec (or throttled_time) between two instants; it never raises: what it cannot read is said in
"absent".

Options, for the tests: --proc <dir> and --cgroup <dir> read fabricated trees in place of /proc and
/sys/fs/cgroup; --samples <n> stops by itself after n lines (then the last line).
"""
import json
import os
import signal
import sys
import threading
import time

PROC = "/proc"
CGROUP = "/sys/fs/cgroup"
PRESSURE = ("cpu", "memory", "io")
STEAL_COLUMN = 7  # /proc/stat, first line: user nice system idle iowait irq softirq steal guest guest_nice
SCAN_EVERY_S = 5.0  # the processes are looked for this often; their schedstat is read at each line
CMDLINE_BYTES = 8192  # enough of a command line to tell the role and the port
ROLES = ("engine", "api_server", "client")
THROTTLE_KEYS = ("nr_throttled", "throttled_usec", "throttled_time")


def role_of(argv):
    """"engine", "api_server", "client" or None, from a process's command line (its arguments).
    vLLM names its engine process "VLLM::EngineCore"; the API server keeps its command (`vllm serve ...`); the
    launcher starts the client as `python -c <code> bench serve ...` (step2_cost/modal_cost.py, CLIENT)."""
    if any("EngineCore" in a for a in argv):
        return "engine"
    pairs = list(zip(argv, argv[1:]))
    if ("bench", "serve") in pairs:
        return "client"
    if any(os.path.basename(a) == "vllm" and b == "serve" for a, b in pairs) or any("APIServer" in a for a in argv):
        return "api_server"
    return None


def parse_pressure(text):
    """/proc/pressure/<name>: {"some": {"avg10": 0.0, ..., "total": 123}, "full": {...}}."""
    out = {}
    for line in text.splitlines():
        parts = line.split()
        if not parts:
            continue
        out[parts[0]] = {k: (float(v) if "." in v else int(v)) for k, v in (p.split("=", 1) for p in parts[1:])}
    if not out:
        raise ValueError("empty")
    return out


def parse_cpu_ticks(text):
    """The numbers of the first line of /proc/stat (the line "cpu", all processors together)."""
    parts = text.split("\n", 1)[0].split()
    if not parts or parts[0] != "cpu" or len(parts) < 2:
        raise ValueError("no cpu line")
    return [int(x) for x in parts[1:]]


def parse_counters(text):
    """A file of "name value" lines (cpu.stat, memory.events): {name: value}."""
    out = {}
    for line in text.splitlines():
        parts = line.split()
        if len(parts) == 2:
            out[parts[0]] = int(parts[1])
    if not out:
        raise ValueError("no counter")
    return out


def parse_schedstat(text):
    """/proc/<pid>/schedstat: [ns on a processor, ns waiting for one, time slices]."""
    values = [int(x) for x in text.split()]
    if len(values) != 3:
        raise ValueError("not three numbers")
    return values


def parse_text(text):
    if not text.strip():
        raise ValueError("empty")
    return text.strip()


def parse_int(text):
    return int(text.strip())


def _read(path):
    with open(path, errors="replace") as f:
        return f.read(65536)


def cgroup_dirs(proc, cgroup):
    """Where the container's cgroup files can be: {"v2": [...], "v1_cpu": [...]}, the most precise folder first.
    /proc/self/cgroup names this process's cgroup; the mount's root is the container's own when the path is not
    visible from inside."""
    v2, v1_cpu = [], []
    try:
        lines = _read(os.path.join(proc, "self", "cgroup")).splitlines()
    except (OSError, ValueError):
        lines = []
    for line in lines:
        parts = line.split(":", 2)
        if len(parts) != 3:
            continue
        rel = parts[2].strip().lstrip("/")
        if not rel or ".." in rel.split("/"):
            continue
        if parts[1] == "":
            v2.append(os.path.join(cgroup, rel))
        elif "cpu" in parts[1].split(","):
            v1_cpu += [os.path.join(cgroup, parts[1], rel), os.path.join(cgroup, "cpu", rel)]
    v2.append(cgroup)
    v1_cpu += [os.path.join(cgroup, "cpu,cpuacct"), os.path.join(cgroup, "cpu")]
    return {"v2": v2, "v1_cpu": v1_cpu}


class Recorder:
    """What one line holds; it keeps which files were already written absent, and which processes are followed."""

    def __init__(self, proc=PROC, cgroup=CGROUP, scan_every=1):
        self.proc, self.cgroup, self.scan_every = proc, cgroup, max(1, int(scan_every))
        dirs = cgroup_dirs(proc, cgroup)
        self.where = {"cpu.stat": dirs["v2"] + dirs["v1_cpu"], "memory.events": dirs["v2"], "cpu.max": dirs["v2"],
                      "cpu.cfs_quota_us": dirs["v1_cpu"], "cpu.cfs_period_us": dirs["v1_cpu"]}
        self.absent = set()
        self.followed = {}  # pid: role
        self.lines = 0

    def _miss(self, line, name, why):
        if name not in self.absent:
            self.absent.add(name)
            line.setdefault("absent", {})[name] = why

    def _get(self, line, path, parse, name=None):
        """The parsed content of a file, or None with the file written absent (once)."""
        name = name or path
        try:
            text = _read(path)
        except (OSError, ValueError) as e:
            self._miss(line, name, type(e).__name__)
            return None
        try:
            value = parse(text)
        except (ValueError, IndexError):
            self._miss(line, name, "not understood: %s" % text[:120].strip())
            return None
        self.absent.discard(name)
        return value

    def _cgroup(self, line, name, parse):
        """A file of the container's cgroup, from the first folder that has it; None, and absent, without one."""
        why = "not found in %s" % ", ".join(self.where[name])
        for folder in self.where[name]:
            try:
                text = _read(os.path.join(folder, name))
            except (OSError, ValueError):
                continue
            try:
                value = parse(text)
            except (ValueError, IndexError):
                why = "not understood: %s" % text[:120].strip()
                continue
            self.absent.discard(name)
            return value
        self._miss(line, name, why)
        return None

    def start(self, interval):
        """The first line: what is read, and the container's processor quota."""
        line = {"t": time.time()}
        quota = {}
        value = self._cgroup(line, "cpu.max", parse_text)
        if value is not None:
            quota["cpu.max"] = value
        else:
            for name in ("cpu.cfs_quota_us", "cpu.cfs_period_us"):
                value = self._cgroup(line, name, parse_int)
                if value is not None:
                    quota[name] = value
        try:
            ticks = os.sysconf("SC_CLK_TCK")
        except (OSError, ValueError, AttributeError):
            ticks = None
        line["start"] = {"interval_s": interval, "scan_every_lines": self.scan_every, "pid": os.getpid(),
                         "proc": self.proc, "cgroup": self.cgroup,
                         "kernel": os.uname().release if hasattr(os, "uname") else None,
                         "clock_ticks_per_s": ticks, "quota": quota}
        return line

    def _scan(self, line):
        """Look for the engines, the API servers and the client among the processes."""
        try:
            pids = [p for p in os.listdir(self.proc) if p.isdigit()]
        except OSError as e:
            self._miss(line, self.proc, type(e).__name__)
            pids = []
        else:
            self.absent.discard(self.proc)
        seen = {}
        for pid in pids:
            try:
                with open(os.path.join(self.proc, pid, "cmdline"), "rb") as f:
                    raw = f.read(CMDLINE_BYTES)
            except OSError:
                continue  # it ended meanwhile, or its line is not ours to read
            argv = [a.decode(errors="replace") for a in raw.split(b"\0") if a]
            role = role_of(argv)
            if role:
                seen[pid] = (role, argv)
        new = {}
        for pid, (role, argv) in seen.items():
            if self.followed.get(pid) != role:
                new[pid] = {"role": role, "ppid": self._ppid(pid),
                            "port": argv[argv.index("--port") + 1] if "--port" in argv[:-1] else None}
            self.followed[pid] = role
        gone = [pid for pid in self.followed if pid not in seen]
        for pid in gone:
            del self.followed[pid]
        if new:
            line["processes"] = new
        if gone:
            line.setdefault("gone", []).extend(gone)
        for role in ROLES:
            if role in self.followed.values():
                self.absent.discard("process " + role)
            else:
                self._miss(line, "process " + role, "no such process")

    def _ppid(self, pid):
        try:  # "pid (name) state ppid ...": the name can hold spaces and brackets
            return int(_read(os.path.join(self.proc, pid, "stat")).rsplit(")", 1)[1].split()[1])
        except (OSError, ValueError, IndexError):
            return None

    def sample(self):
        """One line of the record."""
        began = time.perf_counter()
        line = {"t": time.time()}
        pressure = {}
        for name in PRESSURE:
            value = self._get(line, os.path.join(self.proc, "pressure", name), parse_pressure)
            if value is not None:
                pressure[name] = value
        if pressure:
            line["pressure"] = pressure
        ticks = self._get(line, os.path.join(self.proc, "stat"), parse_cpu_ticks)
        if ticks is not None:
            line["cpu_ticks"] = ticks
            if len(ticks) > STEAL_COLUMN:
                line["steal"] = ticks[STEAL_COLUMN]
                self.absent.discard("steal")
            else:
                self._miss(line, "steal", "the cpu line of %s has %d columns" % (os.path.join(self.proc, "stat"),
                                                                                 len(ticks)))
        if self.lines % self.scan_every == 0:
            self._scan(line)
        schedstat, name, missed = {}, os.path.join(self.proc, "<pid>", "schedstat"), False
        for pid in sorted(self.followed, key=int):
            try:
                schedstat[pid] = parse_schedstat(_read(os.path.join(self.proc, pid, "schedstat")))
            except (OSError, ValueError) as e:
                if os.path.isdir(os.path.join(self.proc, pid)):
                    missed = True
                    self._miss(line, name, "%s for the process %s" % (type(e).__name__, pid))
                else:  # the process ended
                    del self.followed[pid]
                    line.setdefault("gone", []).append(pid)
        if schedstat:
            line["schedstat"] = schedstat
            if not missed:
                self.absent.discard(name)
        for name in ("cpu.stat", "memory.events"):
            value = self._cgroup(line, name, parse_counters)
            if value is not None:
                line[name] = value
        self.lines += 1
        line["took_ms"] = round((time.perf_counter() - began) * 1000, 3)
        return line


def throttle_rise(path, t0, t1):
    """The rise of nr_throttled and of throttled_usec (cgroup v2) or throttled_time (cgroup v1, ns) between the
    instants t0 and t1 (time.time()), read in the record's file: from the last line at or before t0 to the first
    line at or after t1 (the nearest lines when the record does not cover the window: "covers" is then False).
    Returns {"nr_throttled", "throttled_usec", "throttled_time", "t_before", "t_after", "covers", "absent"}; a
    counter the record does not hold is None. Never raises: what cannot be read is said in "absent"."""
    out = dict({k: None for k in THROTTLE_KEYS}, t_before=None, t_after=None, covers=False, absent=None)
    try:
        samples = []
        with open(path, errors="replace") as f:
            for text in f:
                try:
                    row = json.loads(text)
                except ValueError:
                    continue  # a line cut short: the record may be writing it
                if isinstance(row, dict) and isinstance(row.get("cpu.stat"), dict) \
                        and isinstance(row.get("t"), (int, float)):
                    samples.append((row["t"], row["cpu.stat"]))
        if not samples:
            out["absent"] = "the record has no line with cpu.stat"
            return out
        before = [s for s in samples if s[0] <= t0]
        after = [s for s in samples if s[0] >= t1]
        first = before[-1] if before else samples[0]
        last = after[0] if after else samples[-1]
        out.update(t_before=first[0], t_after=last[0], covers=bool(before and after))
        for key in THROTTLE_KEYS:
            a, b = first[1].get(key), last[1].get(key)
            if isinstance(a, int) and isinstance(b, int):
                out[key] = b - a
        if all(out[k] is None for k in THROTTLE_KEYS):
            out["absent"] = "cpu.stat holds none of %s" % ", ".join(THROTTLE_KEYS)
    except Exception as e:  # noqa: BLE001  (a side record must never stop the freeze program)
        out["absent"] = "the record cannot be read: %s" % type(e).__name__
    return out


def describe_rise(rise):
    """One line for a log, from throttle_rise()."""
    if rise.get("absent"):
        return "throttling: not read (%s)" % rise["absent"]
    parts = ["%s %+d" % (k, rise[k]) for k in THROTTLE_KEYS if rise.get(k) is not None]
    return "throttling: %s%s" % (", ".join(parts), "" if rise.get("covers") else " (the record does not cover the "
                                                                                 "whole window)")


def _write(out, line):
    try:
        out.write(json.dumps(line) + "\n")
        out.flush()
    except (OSError, ValueError, TypeError):
        pass  # a line lost; the next one is tried


def _line(recorder, interval=None):
    """A line of the record (its first line when `interval` is given), or what kept it from being gathered."""
    try:
        return recorder.sample() if interval is None else recorder.start(interval)
    except Exception as e:  # noqa: BLE001  (nothing stops the record)
        return {"t": time.time(), "error": "%s: %s" % (type(e).__name__, str(e)[:200])}


def next_turn(k, elapsed, interval):
    """The turn of the line after the turn k, `elapsed` seconds after the first: the first turn still to come. A
    line that came late skips the turns it missed; it does not run them in a burst."""
    return max(k + 1, int(elapsed / interval) + 1)


def run(out_path, interval, proc=PROC, cgroup=CGROUP, samples=None):
    """Record until SIGTERM or SIGINT (or `samples` lines), then write the last line."""
    stop = threading.Event()
    ended = []

    def on_signal(signum, frame):
        ended.append(signal.Signals(signum).name)
        stop.set()

    signal.signal(signal.SIGTERM, on_signal)
    signal.signal(signal.SIGINT, on_signal)
    try:
        out = open(out_path, "a")
    except OSError as e:
        print("cannot write %s: %s" % (out_path, e))
        return 2
    with out:
        recorder = Recorder(proc, cgroup, scan_every=round(SCAN_EVERY_S / interval))
        _write(out, _line(recorder, interval))
        began = time.monotonic()
        k = written = 0  # the turn of the last line, and the lines written
        while not stop.is_set() and (samples is None or written < samples):
            _write(out, _line(recorder))
            written += 1
            k = next_turn(k, time.monotonic() - began, interval)
            stop.wait(max(0.0, began + k * interval - time.monotonic()))
        last = _line(recorder)
        last["end"] = ended[0] if ended else "samples"
        _write(out, last)
    return 0


def main(argv):
    options = {"--proc": PROC, "--cgroup": CGROUP, "--samples": None}
    argv = list(argv)
    for name in options:
        if name in argv:
            k = argv.index(name)
            if k + 1 >= len(argv):
                argv = []
                break
            options[name] = argv[k + 1]
            del argv[k:k + 2]
    try:
        interval = float(argv[1]) if len(argv) == 2 else None
        samples = int(options["--samples"]) if options["--samples"] is not None else None
    except ValueError:
        interval = samples = None
    if interval is None or not 0.01 <= interval <= 3600 or (samples is not None and samples < 0):
        print("usage: python3 machine_state.py <output file> <interval s, 0.01 to 3600> [--proc <dir>] "
              "[--cgroup <dir>] [--samples <n>]")
        return 2
    return run(argv[0], interval, options["--proc"], options["--cgroup"], samples)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
