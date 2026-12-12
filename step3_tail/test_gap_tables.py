"""serve-ladder step3_tail: the tests of gap_tables.py, on a fabricated world whose gaps are known by construction.

Usage: PYTHONDONTWRITEBYTECODE=1 python3 -I -B test_gap_tables.py <empty scratch folder>
Prints one line per check and the counts; exit code 0 when every check holds and every planted defect is seen.

The world (build_world): one level of 900 requests on two copies. Each copy's engine runs steps whose durations are
set by their composition (4 ms, 0.5 ms per answer, 0.004 ms per prompt token read); every time of the plugin's lines
and of the client's file is derived from them, so that the checks of analyze_tail.py hold. A request reads its prompt
in one step, three steps after the previous request of its copy, then produces one token per step; the client gets
token t a known delay after the result of its step. Scenario requests, the slowest of the level by construction:
  100  its long gap falls on a mixed step (another request's 6,000 prompt tokens), the GPU the bottleneck; its way
       back is 0.1 ms shorter for the second token of the gap (a negative "after the engine");
  140  the same on a step of 9,001 tokens in all (no CUDA graph), with 0.7 ms the GPU's times do not cover and
       100 ms more on the way back (the request is over 40 ms per output token);
  180  the step of its long gap did not wait for the GPU (engine CPU); 9,201 tokens in all;
  220  it is absent from one step inside its long gap (engine steps without this request); 9,401 tokens in all;
  260  the step of its long gap has no "g" line (not attributed, counted apart);
  300  two equal longest gaps: the first one counts, and it does not fall on a mixed step;
  340  one gap fewer than its output tokens minus one: set apart from the table and counted;
  500  the step of its long gap was launched on an empty stream (the step before did not wait);
  540  the step of its long gap holds exactly 4,096 tokens in all (the edge of a size);
and 380, preempted by the engine (set apart), 420, 500 ms on its way to the API server and a way back that the
clocks make negative, its first step launched 2 ms after the previous result (table B), while the requests with
the large prompts are the slowest to their first token.
The expected numbers come from the world's own tables, by a short separate computation (truth_*), and from numbers
worked out by hand from the world's formulas: for requests 100 and 140 (table A), and for the nine requests of the
list of table B (its totals, and what is said beside the row "engine CPU").

Planted defects: each one is a change of gap_tables.py's text, loaded as a module; the same checks must then fail.
"""
import contextlib
import io
import json
import math
import os
import statistics
import sys
import types

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import gap_tables  # noqa: E402

LEVEL = "level_03_m9p42"
OFFSET = 1796000000.0  # wall clock minus monotonic clock
N = 900
BIG = {102: 6000, 142: 9000, 182: 9200, 222: 9400, 262: 5500, 302: 6500, 342: 8000, 502: 6300, 542: 4095}
SCENARIOS = (100, 140, 180, 220, 260, 300, 340, 500, 540)
RESULTS = []


def check(name, ok, detail=""):
    RESULTS.append((name, bool(ok)))
    if not QUIET[0]:
        print("%s %s%s" % ("ok  " if ok else "FAIL", name, "" if ok or not detail else ": %s" % (detail,)))


QUIET = [False]


def close(a, b, tol=1e-6):
    return a is not None and b is not None and abs(a - b) <= tol


# ----------------------------------------------------------------------------------------------------------- the world
def start_step(i):
    return 2 + 3 * (i // 2)


def output_tokens(i):
    if i in SCENARIOS or i - 2 in SCENARIOS:
        return 4
    return 6 if i == 218 else 3 + (i // 2) % 4


def prompt_tokens(i):
    return BIG.get(i, 200 + 37 * (i % 11))


def way_back(i, t):
    """The delay between the result of the step of token t and the client's reception of it."""
    if i == 420 and t == 0:
        return 0.0001  # before the end of the step's output processing: the way back comes out negative
    return 0.0015 + 0.0001 * ((i - t) % 4) + (0.1 if (i, t) == (140, 3) else 0.0)


def request_steps(i):
    """The steps that hold request i, in order: the first reads its prompt and gives token 0."""
    k = start_step(i)
    if i == 220:  # absent from step k + 2
        return [k, k + 1, k + 3, k + 4]
    return [k + t for t in range(output_tokens(i))]


def build_copy(c, requests):
    """One copy's engine: its steps with their compositions, durations and times."""
    comp = {0: {"warm": (20, 0, 20)}, 1: {"warm": (1, 20, 20)}}
    for i in requests:
        p = prompt_tokens(i)
        for t, k in enumerate(request_steps(i)):
            comp.setdefault(k, {})[i] = (p, 0, p) if t == 0 else (1, p + t - 1, p)
    last = max(comp)
    assert sorted(comp) == list(range(last + 1)), "a step without a request"
    cpu_bound = {start_step(180) + 3, start_step(500) + 2} if c == 0 else set()
    no_g = {start_step(260) + 3} if c == 0 else set()
    late = {start_step(420)} if c == 0 else set()  # launched 2 ms after the previous result: the engine was idle
    t0 = 5000.0 + 0.0013 * c
    steps, r = {}, {-2: t0 - 0.010, -1: t0 - 0.005}
    for k in range(last + 1):
        prefill = sum(s for s, before, prompt in comp[k].values() if before < prompt)
        decode = sum(1 for s, before, prompt in comp[k].values() if before >= prompt)
        dur = 0.004 + 0.0005 * decode + 0.000004 * prefill + (0.002 if k in late else 0.0)
        r[k] = r[k - 1] + dur
        st = {"k": k, "dur": dur, "prefill": prefill, "decode": decode, "tok": prefill + decode,
              "waited": k not in cpu_bound, "g": k not in no_g, "comp": comp[k], "R": r[k]}
        after_cpu = k - 1 in cpu_bound
        st["e0"] = r[k - 1] - 0.0003 if after_cpu else r[k - 2] + 0.0006
        if k in late:
            st["e0"] = r[k - 1] + 0.002
        elif k - 1 in late:
            st["e0"] = steps[k - 1]["e0"] + 0.0006
        st["s0"], st["s1"] = st["e0"] - 0.0003, st["e0"] - 0.0001
        st["w0"] = r[k] - 0.00005 if k in cpu_bound else max(r[k - 1], st["e0"]) + 0.001
        st["idle"] = 0.0017 if after_cpu else 0.002 if k in late else 0.00002
        nota = 0.0007 if (c, k) == (0, start_step(140) + 3) else 0.0
        st["busy"] = dur + 0.0003 if after_cpu else dur - st["idle"] - nota - (0.002 if k in cpu_bound else 0.0)
        st["fwd"] = st["busy"] - (0.00025 + 0.00001 * (k % 7))
        st["empty"] = None if k == 0 else after_cpu or k in late
        steps[k] = st
    return steps


def build_world(folder, breaks=()):
    """Write the block folder and return the world's own tables. breaks: the defects of a broken world."""
    os.makedirs(folder)
    copies = {str(c): build_copy(c, [i for i in range(N) if i % 2 == c]) for c in (0, 1)}
    reqs, client = {}, {key: [] for key in ("start_times", "ttfts", "itls", "latencies", "input_lens", "output_lens",
                                              "errors", "server_queue_times")}
    for i in range(N):
        steps = copies[str(i % 2)]
        ks = request_steps(i)
        first = steps[ks[0]]
        t_add = first["s0"] - 0.0002
        i1 = t_add - 0.0001
        t_arrive = i1 - 0.0012
        t_send = t_arrive - (0.5 if i == 420 else 0.002)
        times = [steps[k]["R"] + way_back(i, t) for t, k in enumerate(ks)]
        if "early token" in breaks and i == 7:
            times[1] = steps[ks[1]]["R"] - 0.0001
        gaps = [b - a for a, b in zip(times, times[1:])]
        if i == 300:
            gaps[0] = gaps[2]  # two equal longest gaps
        if i == 340:
            gaps = [gaps[0] + gaps[1], gaps[2]]  # two tokens came in one chunk
        reqs[i] = {"copy": str(i % 2), "ks": ks, "t_add": t_add, "i1": i1, "i0": i1 - 0.0002, "t_arrive": t_arrive,
                   "t_send": t_send, "ttft": times[0] - t_send, "gaps": gaps, "p": prompt_tokens(i),
                   "n_out": len(ks), "latency": times[0] - t_send + sum(gaps)}
        for key, v in (("start_times", t_send), ("ttfts", reqs[i]["ttft"]), ("itls", gaps),
                       ("latencies", reqs[i]["latency"]), ("input_lens", reqs[i]["p"]), ("output_lens", len(ks)),
                       ("errors", ""), ("server_queue_times", 0.0001)):
            client[key].append(v)
    client["completed"] = N
    end = max(st["R"] for steps in copies.values() for st in steps.values())
    level = {"name": LEVEL, "kind": "long", "role": "margin", "sec_multiplier": 9.42, "seconds": N / 4.8,
             "num_prompts": N, "completed": N, "t0": OFFSET + 4998.0, "t1": OFFSET + end + 2.0}
    with open(os.path.join(folder, "summary.json"), "w") as f:
        json.dump({"steps": {"levels": [level]}}, f)
    with open(os.path.join(folder, "settings.json"), "w") as f:
        json.dump({"slo_ms": {"ttft": 450, "tpot": 40}}, f)
    with open(os.path.join(folder, LEVEL + ".json"), "w") as f:
        json.dump(client, f)
    clocks = [{"c": {"wall": OFFSET + 4998.5 + 0.5 * j, "mono": 4998.5 + 0.5 * j, "perf": 4998.5 + 0.5 * j}}
              for j in range(int((end - 4998.5) / 0.5) + 3)]
    for c, steps in copies.items():
        lines = [{"h": {"pid": 100 + int(c), "max_num_batched_tokens": 16384, "block_size": 4224,
                        "mamba_cache_mode": "align", "cuda_events": True}}] + clocks
        number = {"warm": 0}
        lines.append({"a": 0, "id": "chatcmpl-warm-00000000", "t": 4999.0, "p": 20, "i0": 4998.9, "i1": 4998.95})
        for n, i in enumerate((i for i in range(N) if str(i % 2) == c), 1):
            number[i] = n
            q = reqs[i]
            lines.append({"a": n, "id": "cmpl-%s-%d-0-0123abcd" % (LEVEL, i), "t": q["t_add"], "p": q["p"],
                          "i0": q["i0"], "i1": q["i1"]})
        for k, st in sorted(steps.items()):
            e0, r = st["e0"], st["R"]
            lines.append({"k": k, "s0": st["s0"], "s1": st["s1"], "nw": 0, "nr": len(st["comp"]), "tok": st["tok"],
                          "r": [[number[i], s, before, prompt] for i, (s, before, prompt) in st["comp"].items()],
                          "e0": e0, "e1": e0 + 0.0002, "p0": e0 + 0.00021, "p1": e0 + 0.00031, "w0": st["w0"],
                          "w1": r, "u0": r + 0.00005, "u1": r + 0.0002})
            if st["g"]:
                lines.append({"g": k, "busy": st["busy"] * 1e3, "fwd": st["fwd"] * 1e3,
                              "idle": None if k == 0 else st["idle"] * 1e3, "empty": st["empty"],
                              "seen": r + 0.00003})
        with open(os.path.join(folder, "steps_gpu%s_pid%d.jsonl" % (c, 100 + int(c))), "w") as f:
            f.write("".join(json.dumps(x) + "\n" for x in lines))
        done = [{"h": {"pid": 200 + int(c)}}] + clocks
        for i in range(N):
            if str(i % 2) == c and not ("lost finished line" in breaks and i == 9):
                q = reqs[i]
                done.append({"f": "cmpl-%s-%d-0" % (LEVEL, i), "ts": q["t_arrive"] + OFFSET + 0.05, "e2e": 0.05,
                             "np": q["p"], "ng": q["n_out"], "nc": 0, "pre": 1 if i == 380 else 0, "fr": "stop"})
        with open(os.path.join(folder, "finished_gpu%s_pid%d.jsonl" % (c, 200 + int(c))), "w") as f:
            f.write("".join(json.dumps(x) + "\n" for x in done))
    return {"copies": copies, "reqs": reqs}


# ------------------------------------------------------------------------------------- the world's own computation
def true_interval(st, span, holds):
    if not holds:
        return {"without": span}
    if not st["g"]:
        return {"not_attributed": span}
    if not st["waited"]:
        return {"cpu": span}
    f = min(span, st["fwd"])
    p = min(span - f, st["busy"] - st["fwd"])
    d = min(span - f - p, st["idle"])
    return {"fwd": f, "prep": p, "idle": d, "not_attributed": span - f - p - d}


def truth_gap(w, i, gi):
    """The lines (s) of gap gi of request i, and whether one of its steps is mixed."""
    q = w["reqs"][i]
    steps = w["copies"][q["copy"]]
    a, b = q["ks"][gi], q["ks"][gi + 1]
    lines, mixed = dict.fromkeys(gap_tables.A_KEYS, 0.0), False
    for k in range(a + 1, b + 1):
        for key, v in true_interval(steps[k], steps[k]["dur"], k in q["ks"]).items():
            lines[key] += v
        mixed = mixed or steps[k]["prefill"] > 0
    lines["after"] = q["gaps"][gi] - (steps[b]["R"] - steps[a]["R"])
    lines["gap"] = q["gaps"][gi]
    return lines, mixed


def kept_requests(w):
    return [i for i in range(N) if i not in (340, 380)]


def tpot(q):
    return (q["latency"] - q["ttft"]) / (q["n_out"] - 1)


def slowest(w, key):
    return sorted(range(N), key=lambda i: (-key(w["reqs"][i]), i))[:(N + 99) // 100]


def truth_first_token(w, i):
    q = w["reqs"][i]
    steps = w["copies"][q["copy"]]
    k = q["ks"][0]
    t1 = max(steps[k]["e0"], q["t_add"])  # the queue ends at the launch of the request's first step
    if steps[k]["g"] and steps[k]["waited"]:  # or at the start of its time on the stream, when it began later
        t1 = max(t1, steps[k]["R"] - steps[k]["busy"])
    lines = dict.fromkeys(gap_tables.B_KEYS, 0.0)
    lines.update({"to_api": q["t_arrive"] - q["t_send"], "api": q["i1"] - q["t_arrive"], "queue": t1 - q["i1"],
                  "output": 0.0002, "ttft": q["ttft"]})
    for key, v in true_interval(steps[k], steps[k]["R"] - t1, True).items():
        lines[key] += v
    back = q["t_send"] + q["ttft"] - (steps[k]["R"] + 0.0002)
    lines["back"] = max(back, 0.0)
    lines["not_attributed"] = q["ttft"] - sum(lines[key] for key in gap_tables.B_KEYS if key != "not_attributed")
    return lines


# --------------------------------------------------------------------------------------------------------- the checks
def run(mod, args):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        code = mod.main(args)
    return code, out.getvalue()


def rows_of(table):
    return {r["key"]: r for r in table["rows"]}


def check_table_a(doc, w):
    a, n = doc["table_a"], doc["sentence"]
    lst = slowest(w, tpot)
    check("A: the list is the scenario requests", sorted(lst) == sorted(SCENARIOS), lst)
    check("A: m, kept, one request of the list set apart", (a["m"], a["kept"]) == (9, 8) and a["set_apart_in_list"] == {
        "its number of gaps is not its number of output tokens minus one": 1, "preempted by the engine": 0}, a)
    check("A: the requests set apart in the level", a["set_apart_in_level"] == {
        "its number of gaps is not its number of output tokens minus one": 1, "preempted by the engine": 1})
    check("A: n40 is 1 (request 140)", a["n40"] == 1 and tpot(w["reqs"][140]) * 1e3 > 40)
    got = {g["i"]: g for g in a["long_gaps"]}
    hand = {100: (2, {"fwd": 28.22, "prep": 0.26, "idle": 0.02, "cpu": 0, "without": 0, "after": -0.1,
                      "not_attributed": 0}),
            140: (2, {"fwd": 39.48, "prep": 0.30, "idle": 0.02, "cpu": 0, "without": 0, "after": 99.9,
                      "not_attributed": 0.7})}
    for i, (j, lines) in hand.items():
        check("A: request %d, numbers worked out by hand" % i, got[i]["j"] == j and all(
            close(got[i]["lines_ms"][key], v, 1e-6) for key, v in lines.items()), got[i])
    longest = {i: max(range(len(w["reqs"][i]["gaps"])), key=w["reqs"][i]["gaps"].__getitem__) for i in got}
    truth = {i: truth_gap(w, i, longest[i]) for i in got}
    check("A: every long gap of the list, line by line", all(
        got[i]["j"] == longest[i] and close(got[i]["lines_ms"][key], truth[i][0][key] * 1e3)
        for i in got for key in gap_tables.A_KEYS))
    k180, k220, k260 = start_step(180) + 3, start_step(220) + 2, start_step(260) + 3
    steps0 = w["copies"]["0"]
    check("A: request 180, the engine CPU line holds its whole step",
          close(got[180]["lines_ms"]["cpu"], steps0[k180]["dur"] * 1e3) and got[180]["lines_ms"]["fwd"] == 0)
    check("A: request 180, fwd and busy of that step beside, outside the sum", a["engine_cpu_beside"][
        "intervals"] == 1 and close(a["engine_cpu_beside"]["fwd_ms"], steps0[k180]["fwd"] * 1e3)
        and close(a["engine_cpu_beside"]["busy_ms"], steps0[k180]["busy"] * 1e3))
    k500 = start_step(500) + 2  # did not wait, and the step after it reads the 6,300 prompt tokens of request 502
    level_cpu = a["engine_cpu_in_level"]
    check("A: the engine CPU intervals whose next step is a mixed step are counted, with their time",
          a["engine_cpu_beside"]["next_step_mixed"] == 0 and level_cpu["over_40_ms"] == {
              "intervals": 1, "next_step_mixed": 0, "next_step_mixed_ms": 0.0, "next_step_launch_ms": 0.0,
              "next_step_launch_median_ms": None}
          and (level_cpu["all"]["intervals"], level_cpu["all"]["next_step_mixed"]) == (2, 1)
          and close(level_cpu["all"]["next_step_mixed_ms"], steps0[k500]["dur"] * 1e3)
          and steps0[k500 + 1]["prefill"] == 6300 and not steps0[k180 + 1]["prefill"], level_cpu)
    # by hand: the call that launched step k500 + 1 runs from 0.3 ms to 0.1 ms before the result of step k500
    check("A: the call that launched the next, mixed step is measured inside the engine CPU interval",
          close(level_cpu["all"]["next_step_launch_ms"], 0.2) and close(
              level_cpu["all"]["next_step_launch_median_ms"], 0.2)
          and a["engine_cpu_beside"]["next_step_launch_ms"] == 0
          and a["engine_cpu_beside"]["next_step_launch_median_ms"] is None, (level_cpu, a["engine_cpu_beside"]))
    check("A: request 220, the step without it", close(got[220]["lines_ms"]["without"], steps0[k220]["dur"] * 1e3)
          and (got[220]["a"], got[220]["b"]) == (k220 - 1, k220 + 1))
    check("A: request 260, a step without a g line is not attributed and counted",
          close(got[260]["lines_ms"]["not_attributed"], steps0[k260]["dur"] * 1e3)
          and a["intervals_without_g_line"] == 1)
    check("A: request 300, the first of two equal gaps", got[300]["j"] == 0 and got[300]["mixed_steps"] == [])
    check("A: request 500, the step launched on an empty stream is cut from its end",
          close(got[500]["lines_ms"]["idle"], 0.0) and got[500]["lines_ms"]["prep"] > 0
          and close(a["prep_by_launch_state_ms"]["stream_empty"], got[500]["lines_ms"]["prep"]))
    states = a["prep_by_launch_state_ms"]
    check("A: busy - fwd by the state at the launch adds up to its line", close(
        sum(states.values()), rows_of(a)["prep"]["total_ms"]) and states["gpu_bottleneck"] > 0)
    rows = rows_of(a)
    for key in gap_tables.A_KEYS + ("gap",):
        total = sum(truth[i][0][key] for i in got) * 1e3
        check("A: total of the line %s" % key, close(rows[key]["total_ms"], total), (rows[key]["total_ms"], total))
    whole = rows["gap"]["total_ms"]
    check("A: the lines add up to the gaps", close(sum(rows[key]["total_ms"] for key in gap_tables.A_KEYS), whole))
    check("A: shares and medians of the list", all(
        close(rows[key]["share_pct"], 100 * rows[key]["total_ms"] / whole)
        and close(rows[key]["median_ms"], statistics.median(truth[i][0][key] for i in got) * 1e3)
        for key in rows) and close(rows["gap"]["share_pct"], 100.0))
    every = [truth_gap(w, i, gi) for i in kept_requests(w) for gi in range(len(w["reqs"][i]["gaps"]))]
    slow = [g for g in every if g[0]["gap"] > 0.040]
    check("A: the numbers of gaps", a["gaps"] == {"list": 8, "over_40_ms": len(slow), "all": len(every)}
          and len(slow) == 3, a["gaps"])
    check("A: medians over every gap over 40 ms and over every gap", all(
        close(rows[key]["others_median_ms"][0], statistics.median(g[0][key] for g in slow) * 1e3)
        and close(rows[key]["others_median_ms"][1], statistics.median(g[0][key] for g in every) * 1e3)
        for key in rows))
    mixed = [i for i in got if truth[i][1]]
    check("sentence: a of m", (n["a"], n["m"]) == (len(mixed), 9)
          and sorted(mixed) == [100, 140, 180, 220, 260, 500, 540], (n["a"], mixed))
    check("sentence: b and c", close(n["b_pct"], 100 * sum(1 for g in every if g[1]) / len(every))
          and close(n["c_pct"], 100 * sum(1 for g in slow if g[1]) / len(slow)), (n["b_pct"], n["c_pct"]))
    ref = {}
    for c, steps in w["copies"].items():
        for st in steps.values():
            if st["g"] and not st["prefill"] and st["decode"] and set(st["comp"]) != {"warm"}:
                ref.setdefault(st["decode"], []).append(st["fwd"])
    ratios = []
    for i in mixed:
        st = steps0[w["reqs"][i]["ks"][longest[i] + 1]]
        if st["g"]:  # request 260's step has no g line: it is counted apart
            ratios.append(st["fwd"] / statistics.median(ref[st["decode"]]))
    x = statistics.median(ratios)
    check("sentence: x and its rounding down", close(n["x"], x) and n["x_rounded_down"] == math.floor(
        x * 10 + 1e-9) / 10 and n["counted_in_x"] == 6 and n["apart"]["without_fwd"] == 1
        and n["distinct_mixed_steps"] == 7, (n["x"], x))
    check("sentence: p, q, r, s", (n["p"], n["q"], n["r"], n["s"]) == (6300, 9400, 1, 3), n)
    check("sizes: the mixed steps by size", sizes_truth(w) == [(s["tokens"], s["steps"], None if s[
        "idle_plus_busy_p95_ms"] is None else round(s["idle_plus_busy_p95_ms"], 6))
        for s in doc["mixed_steps_by_size"]["sizes"]], doc["mixed_steps_by_size"])
    check("sizes: the step of 4,096 tokens in all is in the size 4,096", steps0[start_step(542)]["tok"] == 4096)


def percentile(values, q):
    v = sorted(values)
    pos = (len(v) - 1) * q / 100.0
    lo = int(math.floor(pos))
    hi = min(lo + 1, len(v) - 1)
    return v[lo] + (v[hi] - v[lo]) * (pos - lo)


def sizes_truth(w):
    out = []
    for t in (8192, 4096, 2048, 1024, 512):
        v = [st["idle"] + st["busy"] for steps in w["copies"].values() for st in steps.values()
             if st["g"] and st["prefill"] and st["decode"] and t / 2 < st["tok"] <= t]
        out.append((t, len(v), round(percentile(v, 95) * 1e3, 6) if v else None))
    return out


def check_table_b(doc, w):
    b = doc["table_b"]
    lst = slowest(w, lambda q: q["ttft"])
    check("B: the list holds request 420 and the eight largest prompts",
          sorted(lst) == [102, 142, 182, 222, 262, 302, 342, 420, 502], lst)
    check("B: m, kept, n450, the negative way back", (b["m"], b["kept"], b["n450"], b["way_back_negative"])
          == (9, 9, 1, 1), b)
    truth = {i: truth_first_token(w, i) for i in range(N)}
    rows = rows_of(b)
    wall = 2e-3  # ms: the arrival at the API server goes through the wall clock, written to a fraction of a microsecond
    for key in gap_tables.B_KEYS + ("ttft",):
        total = sum(truth[i][key] for i in lst) * 1e3
        check("B: total of the line %s" % key, close(rows[key]["total_ms"], total, wall if key in ("to_api", "api")
                                                     else 1e-6), (rows[key]["total_ms"], total))
    # by hand, from the world's formulas, for the nine requests of the list (ms): the queue ends at the launch of
    # the first step (0.6 ms after the engine's input) for 182, 262, 420 and 502, and at the start of the step's time
    # on the stream for 102, 222, 302, 342 (4.5 ms of the step before, 0.02 ms of idle) and 142 (0.7 ms more)
    hand = {"queue": 25.70, "fwd": 210.906, "prep": 1.99, "idle": 0.0, "cpu": 45.2, "without": 0.0, "output": 1.8,
            "back": 12.0, "not_attributed": 30.3}
    check("B: the totals of the list, numbers worked out by hand", all(
        close(rows[key]["total_ms"], v, 1e-6) for key, v in hand.items()), {k: rows[k]["total_ms"] for k in hand})
    # by hand: request 182's first step did not wait; its busy is 39.28 ms and its fwd 39.01 ms
    check("B: the engine CPU intervals beside, outside the sum: the list, then every request",
          b["engine_cpu_beside"]["intervals"] == 1 and close(b["engine_cpu_beside"]["fwd_ms"], 39.01)
          and close(b["engine_cpu_beside"]["busy_ms"], 39.28) and b["engine_cpu_in_level"] == b["engine_cpu_beside"],
          (b["engine_cpu_beside"], b["engine_cpu_in_level"]))
    check("B: the requests of the level without lines are counted", (b["requests_of_level"], b[
        "without_lines_in_level"]) == (N, 0), (b["requests_of_level"], b["without_lines_in_level"]))
    check("B: the lines add up to the times to the first token", close(
        sum(rows[key]["total_ms"] for key in gap_tables.B_KEYS), rows["ttft"]["total_ms"]))
    check("B: 500 ms on the way to the API server", close(truth[420]["to_api"], 0.5)
          and rows["to_api"]["total_ms"] > 500 and close(rows["to_api"]["others_median_ms"][0], 500.0, wall))
    check("B: the negative way back is in not attributed, with its sign", close(
        truth[420]["not_attributed"] * 1e3, -0.1) and truth[420]["back"] == 0
        and close(rows["not_attributed"]["others_median_ms"][0], -0.1))
    check("B: a first-token step that did not wait is engine CPU", truth[182]["cpu"] > 0.03 and close(
        rows["cpu"]["total_ms"], truth[182]["cpu"] * 1e3))
    check("B: a first-token step without a g line is not attributed", truth[262]["not_attributed"] > 0.02)
    check("B: medians over every request", all(close(rows[key]["others_median_ms"][1], statistics.median(
        truth[i][key] for i in range(N)) * 1e3, wall if key in ("to_api", "api") else 1e-6) for key in rows))


def suite(mod, root):
    """Every check of gap_tables.py on a fresh world under root."""
    block, out = os.path.join(root, "block"), os.path.join(root, "out")
    w = build_world(block)
    os.makedirs(out)
    before = sorted(os.listdir(block))
    code, text = run(mod, [block, out])
    check("the program ends with code 0 on the world", code == 0, text[-600:])
    check("nothing is written in the block folder", sorted(os.listdir(block)) == before)
    path = os.path.join(out, "gap_tables_%s.json" % LEVEL)
    if not os.path.isfile(path):
        check("the measured file is written", False)
        return
    with open(path) as f:
        raw = f.read()
    doc = json.loads(raw)
    with open(os.path.join(out, "gap_tables_%s_estimated.json" % LEVEL)) as f:
        private = json.load(f)
    check("every check holds, gap_order among them", doc["all_checks_hold"] and [c["name"] for c in doc["checks"]][
        -1] == "gap_order" and len(doc["checks"]) == 14)
    check("the rate is the requests over the planned seconds", close(doc["rate_rps"], 4.8))
    check("the measured file holds nothing estimated, and no md5", "estimat" not in raw.lower()
          and "md5" not in raw.lower())
    if "table_a" not in doc:
        check("the tables are written", False, doc.get("no_table_reason"))
        return
    check_table_a(doc, w)
    check_table_b(doc, w)
    est = private["estimated_block"]
    fwd_total = rows_of(doc["table_a"])["fwd"]["total_ms"]
    other = est["rows"][0]["total_ms"]
    check("estimated block: private, flagged, and its two rows add up to the fwd line", est["estimated"] is True
          and est["published"] is False and close(other + est["rows"][1]["total_ms"], fwd_total)
          and 0 < other < fwd_total and est["mixed_steps_counted"] == 6, est)
    check("table C comes with the tables", doc["table_c"]["counts"]["in_table"] > 2000)
    code, text = run(mod, [block, out])
    check("a second run overwrites its own files", code == 0)
    # broken worlds and refusals
    for label, name in (("lost finished line", "joined"), ("early token", "gap_order")):
        b2, o2 = os.path.join(root, "block_" + name), os.path.join(root, "out_" + name)
        build_world(b2, breaks=(label,))
        os.makedirs(o2)
        code, text = run(mod, [b2, o2])
        with open(os.path.join(o2, "gap_tables_%s.json" % LEVEL)) as f:
            d2 = json.load(f)
        failing = [c["name"] for c in d2["checks"] if not c["ok"]]
        check("broken world (%s): code 2, no table, the reason written" % label, code == 2 and failing == [name]
              and "table_a" not in d2 and name in d2["no_table_reason"], (code, failing))
        with open(os.path.join(o2, "gap_tables_%s_estimated.json" % LEVEL)) as f:
            check("broken world (%s): no estimated block either" % label, json.load(f)["estimated_block"] is None)
    code, text = run(mod, [block, block])
    check("the output folder cannot be the block folder", code == 2 and sorted(os.listdir(block)) == before)
    o3 = os.path.join(root, "out_foreign")
    os.makedirs(o3)
    with open(os.path.join(o3, "gap_tables_%s.json" % LEVEL), "w") as f:
        f.write("someone else's file\n")
    code, text = run(mod, [block, o3])
    with open(os.path.join(o3, "gap_tables_%s.json" % LEVEL)) as f:
        check("a file the program did not write is not overwritten", code == 2 and f.read() == "someone else's file\n")
    code, text = run(mod, [os.path.join(root, "nowhere"), out])
    check("a missing block folder: code 2", code == 2)


# --------------------------------------------------------------------------------------------------- planted defects
PLANTS = [
    ("the interval is filled from its start (idle first)",
     "    f = min(span, max(fwd, 0.0))\n    p = min(span - f, max(busy - fwd, 0.0))\n"
     "    d = min(span - f - p, max(idle or 0.0, 0.0))\n",
     "    d = min(span, max(idle or 0.0, 0.0))\n    p = min(span - d, max(busy - fwd, 0.0))\n"
     "    f = min(span - d - p, max(fwd, 0.0))\n"),
    ("a step without the request is cut like the others", "    if not holds:\n        acc[\"without\"] += span\n"
     "        return True\n", ""),
    ("every wait is taken as waited", "    if st.w1 - st.w0 < at.WAIT_MIN_S:", "    if st.w1 - st.w0 < 0:"),
    ("a step without a g line is taken as engine CPU",
     "        acc[\"not_attributed\"] += span\n        beside[\"no_g_line\"] += 1\n        return True\n",
     "        acc[\"cpu\"] += span\n        return True\n"),
    ("the last of two equal gaps is taken", "key=info[\"gaps\"].__getitem__)",
     "key=lambda t: (info[\"gaps\"][t], t))"),
    ("after the engine loses its sign", "    acc[\"after\"] = gap_s - (lo - first.w1)",
     "    acc[\"after\"] = abs(gap_s - (lo - first.w1))"),
    ("a request with a gap missing is kept", " or len(gaps) != n_out - 1 \\\n", " \\\n"),
    ("a preempted request is kept", "at.whole(r[\"server\"][\"preemptions\"]) != 0", "False"),
    ("the reference is taken one answer higher", "    ref = refs.get(st.decode, (None,))[0]",
     "    ref = refs.get(st.decode + 1, (None,))[0]"),
    ("x is not rounded down", "at.tenth_down(x)", "round(x, 1)"),
    ("a gap is slow from 50 ms", "GAP_SLOW_S = 0.040", "GAP_SLOW_S = 0.050"),
    ("a request is slow from 60 ms per token", "TPOT_SLOW_MS = 40.0", "TPOT_SLOW_MS = 60.0"),
    ("no CUDA graph from 16,384 tokens", "NO_GRAPH_TOKENS = 8192", "NO_GRAPH_TOKENS = 16384"),
    ("the check gap_order always holds", "\"gap_order\", order[\"tokens_before_result\"] == 0,",
     "\"gap_order\", True,"),
    ("the tables are written though a check fails", "    if ok:\n        doc.update(", "    if True:\n        doc.update("),
    ("the engine queue starts at the start of the input's preparation", "    acc[\"queue\"] = t1 - add[\"i1\"]",
     "    acc[\"queue\"] = t1 - add[\"i0\"]"),
    ("a negative way back stays on its line", "    acc[\"back\"] = max(back, 0.0)", "    acc[\"back\"] = back"),
    ("a request is late from 600 ms to the first token", "TTFT_SLOW_MS = 450.0", "TTFT_SLOW_MS = 600.0"),
    ("the sizes take their lower edge", "                if t / 2 < tokens <= t:", "                if t / 2 <= tokens < t:"),
    ("the sizes read idle alone", "groups[t].append(eng[\"gpu\"][k][0] + eng[\"gpu\"][k][1])",
     "groups[t].append(eng[\"gpu\"][k][1])"),
    ("the mixed steps of the base are those of the slow gaps only",
     "            mixed[\"all\"] += bool(cut[2])\n", "            mixed[\"all\"] += bool(cut[2]) and g > GAP_SLOW_S\n"),
    ("the estimated block goes to the measured file", "    if ok:\n        doc.update({\"table_a\": table,",
     "    if ok:\n        doc.update({\"estimated_block\": estimated, \"table_a\": table,"),
    ("the program writes in the block folder", "    if os.path.realpath(out) == os.path.realpath(folder):",
     "    if False:"),
    ("every engine CPU interval is counted as followed by a mixed step",
     "        if after is not None and after.prefill - (own or {}).get(k + 1, 0) > 0:",
     "        if after is not None and after.prefill - (own or {}).get(k + 1, 0) >= 0:"),
    ("the step itself is looked at instead of the next one", "        after = eng[\"steps\"].get(k + 1)\n",
     "        after = eng[\"steps\"].get(k)\n"),
    ("the engine's part forgets the step b", "    for k in range(a + 1, b + 1):\n        if not cut_interval(",
     "    for k in range(a + 1, b):\n        if not cut_interval("),
    ("the engine queue runs to the result of the step before the first step",
     "    t1 = max(x for x in (first.e0, add[\"t\"]) if x is not None)\n",
     "    t1 = max(x for x in (eng[\"steps\"][k1 - 1].w1 if k1 > 0 else None, first.e0, add[\"t\"]) "
     "if x is not None)\n"),
    ("the engine queue ends at the launch even when the first step was behind the step before it on the stream",
     "        t1 = max(t1, first.w1 - gpu1[0])  #", "        t1 = max(t1, first.e0)  #"),
    ("the start of the first step's time on the stream is taken though the step did not wait",
     "            and first.w1 - first.w0 >= at.WAIT_MIN_S:\n        t1 = max(", "            and True:\n        t1 = max("),
    ("the start of the first step's time on the stream is read with fwd, not busy",
     "        t1 = max(t1, first.w1 - gpu1[0])  #", "        t1 = max(t1, first.w1 - eng[\"fwd\"][k1])  #"),
    ("the time to the first token starts its steps at the engine's input, not at T1",
     "    beside, lo = new_beside(), t1\n", "    beside, lo = new_beside(), add[\"i1\"]\n"),
    ("the engine CPU intervals of table B are not counted beside",
     "            \"engine_cpu_beside\": cpu_beside([besides[i] for i in lst[\"indexes\"] if i in besides]),",
     "            \"engine_cpu_beside\": cpu_beside([]),"),
    ("beside table B, nothing is counted over every request",
     "            \"engine_cpu_in_level\": cpu_beside(list(besides.values())),",
     "            \"engine_cpu_in_level\": cpu_beside([]),"),
    ("the requests of the level without lines are not counted",
     "            \"without_lines_in_level\": len(res[\"requests\"]) - len(every[\"ttft\"]),",
     "            \"without_lines_in_level\": len(res[\"requests\"]),"),
    ("the launch call measured is the step's own, not the next step's",
     "                beside[\"cpu_next_launch\"].append(max(0.0, min(st.w1, after.e1) - max(lo, after.e0)))",
     "                beside[\"cpu_next_launch\"].append(max(0.0, min(st.w1, st.e1) - max(lo, st.e0)))"),
    ("the launch call is counted to the end of the interval, not to its own end",
     "                beside[\"cpu_next_launch\"].append(max(0.0, min(st.w1, after.e1) - max(lo, after.e0)))",
     "                beside[\"cpu_next_launch\"].append(max(0.0, st.w1 - max(lo, after.e0)))"),
    ("the launch call of the next step is not measured",
     "            if after.e0 is not None and after.e1 is not None:  #", "            if False:  #"),
]


def mutated(old, new):
    path = os.path.join(HERE, "gap_tables.py")
    with open(path, encoding="utf-8") as f:
        src = f.read()
    assert src.count(old) == 1, "the planted defect's place is found %d times: %r" % (src.count(old), old[:60])
    mod = types.ModuleType("gap_tables_planted")
    mod.__file__ = path
    exec(compile(src.replace(old, new), path, "exec"), mod.__dict__)
    return mod


def main(argv):
    if len(argv) != 1 or not os.path.isdir(argv[0]) or os.listdir(argv[0]):
        print("usage: python3 -I -B test_gap_tables.py <empty scratch folder>")
        return 2
    suite(gap_tables, os.path.join(argv[0], "world"))
    base = list(RESULTS)
    failed = [name for name, ok in base if not ok]
    held = {name for name, ok in base if ok}
    print("\nchecks: %d, failed: %d" % (len(base), len(failed)))
    missed = []
    for n, (label, old, new) in enumerate(PLANTS):
        del RESULTS[:]
        QUIET[0] = True
        try:
            suite(mutated(old, new), os.path.join(argv[0], "plant_%02d" % n))
            seen = [name for name, ok in RESULTS if not ok and name in held]  # checks that hold without it
        except Exception as e:  # noqa: BLE001  (a crash also shows the defect)
            seen = ["crash: %s" % type(e).__name__]
        QUIET[0] = False
        print("%s planted defect: %s%s" % ("seen" if seen else "MISSED", label,
                                           " (%d checks fail, first: %s)" % (len(seen), seen[0]) if seen else ""))
        if not seen:
            missed.append(label)
    print("\nplanted defects: %d, seen: %d, missed: %d" % (len(PLANTS), len(PLANTS) - len(missed), len(missed)))
    return 0 if not failed and not missed else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
