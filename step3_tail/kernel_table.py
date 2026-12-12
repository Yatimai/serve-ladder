"""serve-ladder step3_tail: kernel_table.py, the kernels that take the most time per engine step, by step type, on
the window that nsys traced on copy 0 (table D), and the stop of that copy at the end of the window.

Usage: PYTHONDONTWRITEBYTECODE=1 python3 -I -B kernel_table.py <block folder> <output folder> \
           --nsys <nsys binary> <empty scratch folder>
   or: PYTHONDONTWRITEBYTECODE=1 python3 -I -B kernel_table.py <block folder> <output folder> \
           --reports <nvtx_gpu_proj_trace.csv> <cuda_gpu_trace.csv>
The block folder holds nsys_copy0.nsys-rep and the copy-0 file of the engine plugin, steps_gpu0_pid*.jsonl. With
--nsys, two of nsys's own reports are made from a copy of the report file in the scratch folder (nothing is written
in the block folder); with --reports, the two CSV files are read as given. It writes kernel_table.json in the output
folder and overwrites only a file that carries its own signature. Exit code 0 when the table is written; 2 when the
traced steps cannot be aligned on the plugin's steps; 1 when an input cannot be read (the message says why).

How a kernel is joined to a step, by the times.
1. nvtx_gpu_proj_trace gives, for each range vLLM's "cuda" profiler put around a step
   (execute_context_<n>(<tokens>)_generation_<n>(<tokens>)), the start of its projection on the GPU.
2. The traced steps are aligned on the plugin's steps by the sequence of their compositions, with check_nsys.py's
   own functions (the offset that matches the most ranges; a tie or fewer than 90% matched: refused).
3. cuda_gpu_trace gives each kernel and each memory operation of the GPU with its start and its duration. An
   operation belongs to the traced step whose range starts last at or before the operation's start; the operations
   of a step are thus those from the start of its range to the start of the next step's range: its forward pass,
   its sampling, and what the GPU runs before the next step's range starts. The last traced step has no next range
   and is not counted, as are the steps whose composition does not match their range.
The step types: decode only (no prompt token read), and mixed (prompt tokens read and at least one answer) by the
prompt tokens read: 1-512, 513-1,024, 1,025-2,048, 2,049-4,096, more than 4,096 with at most 8,192 tokens in all, and
more than 8,192 tokens in all (no CUDA graph); the steps that only read prompts are not in the table, and are counted.
For each type with at least 10 steps in the window: the 5 kernels with the largest median time per step (the time of
a kernel in a step is the sum of its launches there, 0 when it is absent; ties by name), each with that median and
its share of the type's GPU time (its time summed over the type's steps, over the time of every operation of these
steps). A type with fewer than 10 steps is not filled.

The window: the plugin's steps from the first traced step to the last; its size is their number (a step without
tokens has no range). The stop at the end of the window: the largest time between the results of two consecutive
steps of copy 0 (w1 of the plugin's lines) from the last traced step on, the time that ends with its own result
included (the capture ends inside the window's last step), in seconds.
"""
import bisect
import csv
import glob
import json
import os
import shutil
import statistics
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import check_nsys  # noqa: E402  (the plugin's steps, the ranges' names and the alignment)

MIN_STEPS = 10  # a type is filled only with at least this many steps in the window
TOP = 5  # kernels per type
MATCH_MIN = 0.9  # the share of the ranges whose composition must match
NO_GRAPH_TOKENS = 8192
MIXED_EDGES = (512, 1024, 2048, 4096)  # the upper edges of the first four mixed types, in prompt tokens read
PROJ_COLUMNS = ("Name", "Projected Start (ns)")
KERNEL_COLUMNS = ("Name", "Start (ns)", "Duration (ns)")
SIGNATURE = '{\n "written_by": "kernel_table.py"'


def refuse(message):
    raise SystemExit("kernel_table.py: " + message)


def nsys_reports(rep, nsys, scratch):
    """The two CSV reports of nsys, made in the scratch folder from a copy of the report file."""
    if os.listdir(scratch):
        refuse("the scratch folder must be empty")
    local = os.path.join(scratch, "copy0.nsys-rep")
    shutil.copyfile(rep, local)
    prefix = os.path.join(scratch, "report")
    r = subprocess.run([nsys, "stats", "--report", "nvtx_gpu_proj_trace", "--report", "cuda_gpu_trace", "--format",
                        "csv", "--force-export=true", "--output", prefix, local], capture_output=True, text=True)
    said = "; nsys stats (exit code %d) said: %s" % (r.returncode, (r.stdout + r.stderr).strip()[-1500:])
    found = [glob.glob(prefix + "*%s*.csv" % name) for name in ("nvtx_gpu_proj_trace", "cuda_gpu_trace")]
    if r.returncode or any(len(f) != 1 for f in found):
        refuse("nsys stats wrote %s report files%s" % ([len(f) for f in found], said))
    return found[0][0], found[1][0]


def read_ranges(path):
    """The step ranges of the projection report: composition and start (ns), in the order of their starts."""
    out = []
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        if not set(PROJ_COLUMNS) <= set(reader.fieldnames or []):
            refuse("unknown header of nsys's projection report: %s" % reader.fieldnames)
        for row in reader:
            m = check_nsys.NAME.match(row["Name"].strip())
            if m:
                out.append({"comp": tuple(int(x) for x in m.groups()), "start_ns": int(row[PROJ_COLUMNS[1]])})
    out.sort(key=lambda r: r["start_ns"])
    return out


def aligned_steps(ranges, every):
    """The plugin's step of each range, with check_nsys.py's rule: (steps, offset), the reading (all the steps, or
    the steps with tokens) that matches the most compositions."""
    best = None
    for steps in (every, [x for x in every if x["tok"] > 0]):
        o, matched = check_nsys.align(ranges, steps)
        if best is None or matched > best[2]:
            best = (steps, o, matched)
    steps, o, matched = best
    if o is None or not ranges or matched < MATCH_MIN * len(ranges):
        return None, None, matched
    return steps, o, matched


def step_type(comp):
    """The type of a step from its composition (prompt requests, their tokens, answers, their tokens): "decode"; or
    the rank 0..5 of its mixed type; None for a step that only reads prompts."""
    _, prompt_tokens, answers, answer_tokens = comp
    if not answers:
        return None
    if not prompt_tokens:
        return "decode"
    if prompt_tokens + answer_tokens > NO_GRAPH_TOKENS:
        return len(MIXED_EDGES) + 1
    return bisect.bisect_left(MIXED_EDGES, prompt_tokens)


def read_operations(path, starts):
    """Per traced step (its rank among the ranges), the time of each operation's name (ns), from the kernel report;
    the operations before the first range are counted apart."""
    per_step, before = [dict() for _ in starts], 0
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        if not set(KERNEL_COLUMNS) <= set(reader.fieldnames or []):
            refuse("unknown header of nsys's kernel report: %s" % reader.fieldnames)
        for row in reader:
            j = bisect.bisect_right(starts, int(row[KERNEL_COLUMNS[1]])) - 1
            if j < 0:
                before += 1
                continue
            name = row["Name"].strip()
            per_step[j][name] = per_step[j].get(name, 0) + int(row[KERNEL_COLUMNS[2]])
    return per_step, before


def type_rows(members):
    """The kernels of one type: members is the list of its steps' {name: ns}."""
    names = sorted({name for ops in members for name in ops})
    whole = sum(sum(ops.values()) for ops in members)
    rows = [{"kernel": name, "median_ms": statistics.median(ops.get(name, 0) for ops in members) / 1e6,
             "share_pct": 100.0 * sum(ops.get(name, 0) for ops in members) / whole if whole else None}
            for name in names]
    rows.sort(key=lambda r: (-r["median_ms"], r["kernel"]))
    return rows[:TOP], statistics.median(sum(ops.values()) for ops in members) / 1e6


def stop_after(every, last_rank):
    """The largest time between the results of two consecutive steps from the last traced one on (s), the time
    that ends with its own result included, and the step it ends with."""
    worst = (None, None)
    for prev, cur in zip(every, every[1:]):
        if cur["k"] >= last_rank and cur["k"] == prev["k"] + 1 and "w1" in cur and "w1" in prev:
            gap = cur["w1"] - prev["w1"]
            if worst[0] is None or gap > worst[0]:
                worst = (gap, cur["k"])
    return worst


def analyse(folder, proj_csv, kernel_csv):
    ranges = read_ranges(proj_csv)
    every = check_nsys.steps_from_plugin(folder)
    steps, o, matched = aligned_steps(ranges, every)
    doc = {"written_by": "kernel_table.py", "block_folder": os.path.basename(os.path.normpath(folder)),
           "min_steps": MIN_STEPS, "kernels_per_type": TOP,
           "window": {"ranges_traced": len(ranges), "compositions_matched": matched, "aligned": steps is not None}}
    if steps is None:
        doc["no_table_reason"] = "the traced steps cannot be aligned on the plugin's steps"
        return doc
    per_step, before = read_operations(kernel_csv, [r["start_ns"] for r in ranges])
    groups, left = {}, {"last_traced_step": 1, "composition_not_matched": 0, "prompt_reading_only": 0}
    for j, r in enumerate(ranges[:-1]):
        cur = steps[o + j]
        if cur["comp"] != r["comp"]:
            left["composition_not_matched"] += 1
            continue
        kind = step_type(cur["comp"])
        if kind is None:
            left["prompt_reading_only"] += 1
            continue
        groups.setdefault(kind, []).append(per_step[j])
    types = []
    for kind in ["decode"] + list(range(len(MIXED_EDGES) + 2)):
        members = groups.get(kind, [])
        row = {"type": "decode_only" if kind == "decode" else "mixed", "bucket": None if kind == "decode" else kind,
               "steps": len(members), "filled": len(members) >= MIN_STEPS, "kernels": [], "gpu_time_median_ms": None}
        if row["filled"]:
            row["kernels"], row["gpu_time_median_ms"] = type_rows(members)
        types.append(row)
    stop_s, stop_k = stop_after(every, steps[o + len(ranges) - 1]["k"])
    doc["window"].update({"first_step": steps[o]["k"], "last_step": steps[o + len(ranges) - 1]["k"],
                          "window_steps": steps[o + len(ranges) - 1]["k"] - steps[o]["k"] + 1,
                          "steps_in_table": sum(len(v) for v in groups.values()), "steps_not_counted": left,
                          "operations_before_the_window": before})
    doc.update({"types": types, "stop_after_window_s": stop_s, "stop_after_window_step": stop_k})
    return doc


def own_file(path):
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            return f.read(len(SIGNATURE)) == SIGNATURE
    except OSError:
        return False


def main(argv):
    if len(argv) != 5 or argv[2] not in ("--nsys", "--reports"):
        print("usage: python3 -I -B kernel_table.py <block folder> <output folder> --nsys <nsys binary> <empty scratch "
              "folder>\n   or: python3 -I -B kernel_table.py <block folder> <output folder> --reports "
              "<nvtx_gpu_proj_trace.csv> <cuda_gpu_trace.csv>")
        return 1
    folder, out = argv[0], argv[1]
    path = os.path.join(out, "kernel_table.json")
    if not os.path.isdir(folder) or not os.path.isdir(out) or os.path.realpath(out) == os.path.realpath(folder):
        print("kernel_table.py: the block folder and the output folder must be two folders")
        return 1
    if os.path.lexists(path) and (os.path.islink(path) or not own_file(path)):
        print("kernel_table.py: nothing written; not written by this program: %s" % path)
        return 1
    try:
        if argv[2] == "--nsys":
            proj_csv, kernel_csv = nsys_reports(os.path.join(folder, "nsys_copy0.nsys-rep"), argv[3], argv[4])
        else:
            proj_csv, kernel_csv = argv[3], argv[4]
        doc = analyse(folder, proj_csv, kernel_csv)
    except SystemExit as e:
        print(e)
        return 1
    except (OSError, ValueError, KeyError) as e:
        print("kernel_table.py: an input cannot be read: %r" % (e,))
        return 1
    with open(path, "w", encoding="utf-8") as f:
        f.write(json.dumps(doc, indent=1, allow_nan=False) + "\n")
    w = doc["window"]
    print("ranges traced %d, compositions matched %d" % (w["ranges_traced"], w["compositions_matched"]))
    if "types" not in doc:
        print("no table: %s" % doc["no_table_reason"])
        print("exit code 2")
        return 2
    for t in doc["types"]:
        print("%s%s: %d steps%s" % (t["type"], "" if t["bucket"] is None else " %d" % t["bucket"], t["steps"],
                                    "" if t["filled"] else " (fewer than %d: not filled)" % MIN_STEPS))
    print("stop after the window: %s s" % ("n/a" if doc["stop_after_window_s"] is None
                                           else "%.3f" % doc["stop_after_window_s"]))
    print("written: kernel_table.json")
    print("exit code 0")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
