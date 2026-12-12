"""serve-ladder step3_tail: a check of the engine plugin against nsys: the steps reconstructed
from the engine plugin's lines agree with nsys, on the steps nsys traced.

Reads a block folder of a step-3 run that holds nsys_copy0.nsys-rep and the copy-0 file steps_gpu0_pid*.jsonl.
1. nsys's own report nvtx_gpu_proj_trace (run by the nsys given on the command line, on a copy of the report in a
   scratch folder, so nothing is written into the block folder) gives, for each NVTX range vLLM's "cuda" profiler put
   around a step (execute_context_<n>(<tokens>)_generation_<n>(<tokens>), vllm/v1/worker/gpu_worker.py), its
   projection on the GPU, from its first to its last GPU operation; only the projection's start is read (point 4).
2. The steps of the plugin's file get the same composition: a request of a step is a context request when it had
   computed fewer tokens than its prompt before the step (vLLM counts a request as context while it has no output
   token: the two differ only for a request recomputed after a preemption), and the step's tokens are summed by kind.
3. The traced steps are aligned on the plugin's steps by the sequence of compositions: the offset that matches the most
   ranges wins (ties: refused).
4. For each aligned step k whose duration is exactly known (its wait waited, w1 - w0 >= 0.2 ms, the previous
   engine step's wait waited too, and k was launched before the previous step's result was in hand, e0_k <= R_{k-1},
   so that the GPU went from one step to the next without idling), whose next engine step is traced too, the interval
   R_k - R_{k-1} (R = w1) is
   compared with the time on the GPU from the start of step k's range to the start of step k+1's: the range of a
   step holds its forward pass only, the sampling of the tokens runs in a later call, outside the range
   (vllm/v1/worker/gpu_worker.py), and this gap holds it.
nsys 2026.1.3 writes its columns with their unit ("Projected Start (ns)") and the names of the ranges of the default
domain with a ":" in front (":execute_context_..."): both are read; any other header stops the program.
Rule (written before any run): it holds when at least 95% of these steps differ by less than 1 ms.
Prints the counts, the median, 5th and 95th percentiles of the difference, writes nothing in the block folder; exit
code 0 when the rule holds, 2 when it fails, 1 when the input cannot be read (the message says why).
Usage: PYTHONDONTWRITEBYTECODE=1 python3 -I -B check_nsys.py <block folder> <nsys binary> <empty scratch folder>
"""
import csv
import glob
import json
import os
import re
import shutil
import subprocess
import sys

NAME = re.compile(r"^:?execute_context_(\d+)\((\d+)\)_generation_(\d+)\((\d+)\)$")
START, DURATION = "Projected Start (ns)", "Projected Duration (ns)"
WAIT_MIN_S = 0.0002
TOLERANCE_S = 0.001
SHARE_MIN = 0.95


def ranges_from_nsys(rep, nsys, scratch):
    local = os.path.join(scratch, "copy0.nsys-rep")
    shutil.copyfile(rep, local)
    prefix = os.path.join(scratch, "proj")
    r = subprocess.run([nsys, "stats", "--report", "nvtx_gpu_proj_trace", "--format", "csv", "--force-export=true",
                        "--output", prefix, local], capture_output=True, text=True)
    # nsys 2026.1.3 exits with 0 on a report it cannot read, and writes an empty CSV: its own words say why
    said = "; nsys stats (exit code %d) said: %s" % (r.returncode, (r.stdout + r.stderr).strip()[-1500:])
    path = glob.glob(prefix + "*nvtx_gpu_proj_trace*.csv")
    if r.returncode or len(path) != 1:
        raise SystemExit("nsys stats wrote %d projection files%s" % (len(path), said))
    out = []
    with open(path[0], newline="") as f:
        reader = csv.DictReader(f)
        if not {"Name", START, DURATION} <= set(reader.fieldnames or []):
            raise SystemExit("unknown header of nsys's projection: %s%s" % (reader.fieldnames, said))
        for row in reader:
            m = NAME.match(row["Name"].strip())
            if m:
                out.append({"comp": tuple(int(x) for x in m.groups()), "start_ns": int(row[START])})
    out.sort(key=lambda r: r["start_ns"])
    return out


def steps_from_plugin(folder):
    files = glob.glob(os.path.join(folder, "steps_gpu0_pid*.jsonl"))
    if len(files) != 1:
        raise SystemExit("expected one steps_gpu0_pid*.jsonl, found %d" % len(files))
    steps = []
    with open(files[0]) as f:
        for line in f:
            rec = json.loads(line)
            if "k" not in rec:
                continue
            ctx_n = ctx_t = gen_n = gen_t = 0
            for _, s, before, prompt in rec["r"]:
                if before is not None and prompt is not None and before < prompt:
                    ctx_n, ctx_t = ctx_n + 1, ctx_t + s
                else:
                    gen_n, gen_t = gen_n + 1, gen_t + s
            rec["comp"] = (ctx_n, ctx_t, gen_n, gen_t)
            steps.append(rec)
    steps.sort(key=lambda r: r["k"])
    for prev, cur in zip(steps, steps[1:]):  # the engine's previous step, whatever the profiler annotated
        cur["prev_w1"] = prev.get("w1") if prev["k"] == cur["k"] - 1 else None
        prev_waited = "w0" in prev and "w1" in prev and prev["w1"] - prev["w0"] >= WAIT_MIN_S
        cur["exact"] = (cur["prev_w1"] is not None and prev_waited and "e0" in cur and "w0" in cur and "w1" in cur
                        and cur["w1"] - cur["w0"] >= WAIT_MIN_S and cur["e0"] <= cur["prev_w1"])
    return steps


def align(ranges, steps):
    """The offset o (steps[o + j] <-> ranges[j]) that matches the most compositions; None on a tie."""
    best, scores = None, {}
    comps = [s["comp"] for s in steps]
    for o in range(0, len(steps) - len(ranges) + 1):
        scores[o] = sum(1 for j, r in enumerate(ranges) if comps[o + j] == r["comp"])
    if not scores:
        return None, 0
    top = max(scores.values())
    winners = [o for o, v in scores.items() if v == top]
    best = winners[0] if len(winners) == 1 else None
    return best, top


def main():
    folder, nsys, scratch = sys.argv[1], sys.argv[2], sys.argv[3]
    if os.listdir(scratch):
        raise SystemExit("the scratch folder must be empty")
    ranges = ranges_from_nsys(os.path.join(folder, "nsys_copy0.nsys-rep"), nsys, scratch)
    every = steps_from_plugin(folder)
    # whether vLLM's worker annotates the steps without tokens is not assumed: both readings are tried, the better wins
    best = None
    for label, steps in (("all steps", every), ("steps with tokens", [x for x in every if x["tok"] > 0])):
        o, matched = align(ranges, steps)
        print("%s: ranges traced %d, plugin steps %d, best offset %s, compositions matched %d"
              % (label, len(ranges), len(steps), o, matched))
        if best is None or matched > best[2]:
            best = (steps, o, matched)
    steps, o, matched = best
    if o is None or not ranges or matched < 0.9 * len(ranges):
        print("RULE FAILS: the traced steps cannot be aligned (fewer than 90% of the compositions match, or a tie)")
        sys.exit(2)
    diffs, others = [], []
    for j, r in enumerate(ranges[:-1]):  # the last traced step has no next range
        k = o + j
        cur = steps[k]
        if r["comp"] != cur["comp"] or "w0" not in cur or "w1" not in cur or cur.get("prev_w1") is None:
            continue
        if steps[k + 1]["k"] != cur["k"] + 1:  # the engine's next step has no range: no start-to-start gap for k
            continue
        gap_s = (ranges[j + 1]["start_ns"] - r["start_ns"]) / 1e9  # from the start of step k to the next's
        (diffs if cur.get("exact") else others).append((cur["w1"] - cur["prev_w1"]) - gap_s)
    if others:  # shown apart, not judged (their duration on the CPU's clock is not exact)
        o_srt = sorted(others)
        print("steps not judged (duration not exact): %d; difference median %.3f ms, 95th %.3f ms"
              % (len(others), 1000 * o_srt[len(o_srt) // 2], 1000 * o_srt[int(0.95 * (len(o_srt) - 1))]))
    if not diffs:
        print("RULE FAILS: no aligned step with an exact duration to compare")
        sys.exit(2)
    within = sum(1 for d in diffs if abs(d) < TOLERANCE_S)
    srt = sorted(diffs)
    print("aligned steps with an exact duration: %d; within 1 ms: %d (%.1f%%); difference (interval - start-to-start "
          "gap), "
          "median %.3f ms, 5th %.3f ms, 95th %.3f ms"
          % (len(diffs), within, 100.0 * within / len(diffs), 1000 * srt[len(srt) // 2],
             1000 * srt[int(0.05 * (len(srt) - 1))], 1000 * srt[int(0.95 * (len(srt) - 1))]))
    ok = within >= SHARE_MIN * len(diffs)
    print("RULE HOLDS" if ok else "RULE FAILS")
    sys.exit(0 if ok else 2)


if __name__ == "__main__":
    main()
