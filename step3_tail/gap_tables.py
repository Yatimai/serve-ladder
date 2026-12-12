"""serve-ladder step3_tail: gap_tables.py, "where the milliseconds go" for one level of a block that ran with the step
recorder (the engine plugin of tail_plugins/). It reads the block folder with the functions of analyze_tail.py and
computes, for each level analysed:
  table A   the longest gap between two tokens of each of the 1% slowest requests by time per output token, cut into
            measured lines; the same cut applied to every gap over 40 ms and to every gap of the level;
  the numbers of the measured sentence under table A (how many of these gaps fell on a step that also read another
            request's prompt, against all the gaps of the level; how long these steps lasted on the GPU against steps
            without prompt reading that held the same number of answers);
  table B   the time to the first token of each of the 1% slowest requests by time to first token, cut the same way;
  table C   the GPU time of the level's steps by number of answers and prompt tokens read (analyze_tail.py's);
  the mixed steps of the level by size, for the rule that chooses the step size to try next (remedies_rule.py);
  and, in a second file that is never published, the estimated block of table A.

Usage: PYTHONDONTWRITEBYTECODE=1 python3 -I -B gap_tables.py <block folder> <output folder> [--all-levels]
It writes gap_tables_<level>.json and gap_tables_<level>_estimated.json in the output folder, never in the block
folder, and overwrites only files that carry its own signature. Exit code 0 when every check holds and the tables are
written; 2 when a check fails (the files are written, without tables, with the reason) or an input is missing. Python
standard library only.

The words.
- The list: the 1% slowest requests of the level by time per output token: the ceiling of 1% of the requests with at
  least two output tokens, the slowest first; m is its size. For table B, the same by time to first token.
- The long gap of a request: its longest gap between two tokens as the client measured it (the list itls of vllm
  bench serve --save-detailed; the first one on a tie). A request whose number of gaps is not its number of output
  tokens minus one is set apart from the table and counted.
- The steps of a gap: the engine steps that produced its two tokens, read in the plugin's lines: the first token
  comes out of the step that ends the reading of the request's prompt, each next token out of the next step that
  holds the request. Step a gives token j, step b token j + 1; usually b = a + 1.
- A mixed step: a step that also holds a chunk of the reading of another request's prompt (the prompt tokens read in
  the step minus the request's own, above 0). An answer of a step: a request whose prompt is read and that produces
  a token there.
- Measured: read on a clock (the client's and the engine's, both CLOCK_MONOTONIC in the container; the GPU's, by the
  plugin's CUDA events) or counted in the plugin's lines. Estimated: what depends on a case that was not observed
  (the same step without the others' prompt reading).

The rule that fills table A.
(a) For each request of the list: its long gap g = c(j+1) - c(j), read at the client, and its steps a and b.
(b) R(k) is the time the result of step k is in hand (w1 of its line). The gap splits into two parts that add up
    exactly: the engine's, R(b) - R(a), and "after the engine", (c(j+1) - R(b)) - (c(j) - R(a)), the difference
    between the two tokens' ways back (output processing, API server, stream, router, client); it can be negative and
    is written with its sign.
(c) The engine's part is cut step by step, for each step k from a + 1 to b, with I(k) = R(k) - R(k-1):
    - k does not hold the request: I(k) goes to "engine steps without this request";
    - k holds the request and has no "g" line, or a "g" line without fwd: I(k) goes to "not attributed", and the gap
      is counted apart;
    - k holds the request and its wait waited (w1 - w0 >= 0.2 ms: the GPU was the bottleneck at the end of the
      step): I(k) is filled from its end, along the step's time on the GPU's stream: first fwd (at most fwd(k)), then
      busy - fwd (at most busy(k) - fwd(k)), then idle (at most idle(k)); what is left goes to "not attributed".
      From its end, because vLLM launches step k before the result of step k - 1 is in hand (a queue of two steps):
      the start of k's work can fall before R(k-1);
    - k holds the request and its wait did not wait (the CPU was giving the step): I(k) goes to "engine CPU, the GPU
      not being the bottleneck"; the fwd and busy of these steps are written beside, outside the sum, with their
      number (a simplification, said as such: part of that time may have been GPU work), and with the number and
      the time of those whose next step is a mixed step (it reads another request's prompt), and the time the call
      that launched that next step took inside these intervals (from e0 to e1 of the next step, cut at the ends of
      the interval: the engine's thread was launching it).
(d) The columns: the sum over the gaps of the list, its share of the sum of these gaps, the median per gap; then the
    median per gap of the same rule applied to every gap over 40 ms of the level, and to every gap of the level.
(e) The sentence's numbers: a, the gaps of the list with at least one mixed step among a + 1 .. b; b_pct and c_pct,
    the same share over every gap of the level and over its gaps over 40 ms; x, the median, over the distinct mixed
    steps of these gaps that hold the request and have fwd and a reference, of fwd over the reference, rounded down
    to the tenth; the reference of a step is the median fwd of the level's steps without any prompt token read that
    hold exactly the same number of answers, both copies together, when there are at least 10 of them; p, q, r: the
    median and the largest number of other requests' prompt tokens, and the median number of answers, over the
    distinct mixed steps of these gaps that hold the request; s, the gaps among the a whose mixed step holds more
    than 8,192 tokens in all (beyond that size vLLM 0.34.0 runs without a CUDA graph); n40, the requests of the list
    over 40 ms per output token.
(f) The estimated block (second file, never published): for each mixed step counted in x, the part of its fwd
    counted in the gap that exceeds the reference goes to "other requests' prompt reading"; the rest of the fwd line
    is "the answers' own work".
(g) Before writing: the checks of analyze_tail.py (every request joined in one copy, the order of the times, the
    continuity of the steps, the GPU events' checks) and one more, gap_order: no token of a kept request reaches the
    client before the result of its step is in hand. If one fails: no table, the reason written in its place.

Table B. The window from the send to the first token: the way to the API server (t_arrive - t_send), the API server
and the engine's input (t_in - t_arrive), the engine's queue (T1 - t_in; T1 is the launch of the request's first
step, max(e0(k1), t_add), or, when that step waited for the GPU and its time on the GPU's stream began later, the
start of that time, R(k1) - busy(k1): until then the step was behind the step before it on the stream), then
the steps k1 .. kf that read the request's prompt, cut by rule (c) (the first one from T1), the output processing of
the first token's step (u1(kf) - R(kf)), and the way back (t_first - u1(kf); when negative it moves to "not
attributed" with its sign, and the request is counted). The lines add up to the client's time to first token.
Beside, outside the sum, as under table A: the number of the intervals of the row "engine CPU", with the fwd and the
busy of their steps, over the list and over every request of the level; and the requests of the level without
lines, which are in no column.

Points read where the rule could be read two ways.
1. A request the engine preempted (its finished line's count is not 0, or missing) is set apart from table A: its
   tokens can no longer be followed step by step.
2. A request is also set apart when the steps that follow the end of its prompt reading are not as many as its
   output tokens, or when a step or a time of its gap is missing.
3. A "g" line without fwd is treated as a missing "g" line; an idle that the plugin could not measure (null) counts
   as 0: what exceeds busy then goes to "not attributed".
4. The medians of the columns "every gap over 40 ms" and "every gap" are taken line by line (the median of a line
   over these gaps), so they do not add up to the median gap.
5. The mixed steps by size: the level's steps with prompt tokens read and at least one answer, with a "g" line and a
   measured idle, grouped by their number of tokens in all: more than T / 2 and at most T, for T = 8192, 4096, 2048,
   1024, 512; for each size, their number and the 95th percentile of idle + busy.
6. The state of a step at its launch, for the busy - fwd line: "GPU bottleneck" when the step was launched before
   the previous result was in hand and the previous wait waited; else "stream empty" when the stream was empty at
   the step's first event; else "other".
"""
import array
import json
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analyze_tail as at  # noqa: E402  (the reading functions and the checks)

A_KEYS = ("fwd", "prep", "idle", "cpu", "without", "after", "not_attributed")  # the seven lines of table A
B_KEYS = ("to_api", "api", "queue", "fwd", "prep", "idle", "cpu", "without", "output", "back", "not_attributed")
GAP_SLOW_S = 0.040  # a gap "over 40 ms"
TPOT_SLOW_MS = 40.0  # a request over 40 ms per output token
TTFT_SLOW_MS = 450.0  # a request over 450 ms to the first token
NO_GRAPH_TOKENS = 8192  # a step over this many tokens in all runs without a CUDA graph (vLLM 0.34.0)
SIZES = (8192, 4096, 2048, 1024, 512)  # the step sizes of point 5
LAUNCH_STATES = ("gpu_bottleneck", "stream_empty", "other")
SIGNATURE = '{\n "written_by": "gap_tables.py"'


# ------------------------------------------------------------------------------------------------- one engine interval
def launch_state(eng, k):
    """Point 6: the state of step k at its launch."""
    if at.exact_duration(eng, k):
        return "gpu_bottleneck"
    return "stream_empty" if eng["gpu"][k][2] is True else "other"


def cut_interval(eng, k, lo, holds, acc, beside, own=None):
    """Rule (c) for the engine interval (lo, R(k)]: its time added to the lines acc (s); beside counts what is said
    under the table; own maps the steps that hold the request to its own prompt tokens read there. False when the
    step or a time is missing."""
    st = eng["steps"].get(k)
    if st is None or st.w1 is None or lo is None:
        return False
    span = st.w1 - lo
    if not holds:
        acc["without"] += span
        return True
    gpu, fwd = eng["gpu"].get(k), eng["fwd"].get(k)
    if gpu is None or fwd is None or st.w0 is None:
        acc["not_attributed"] += span
        beside["no_g_line"] += 1
        return True
    busy, idle = gpu[0], gpu[1]
    if st.w1 - st.w0 < at.WAIT_MIN_S:
        acc["cpu"] += span
        beside["cpu_intervals"] += 1
        beside["cpu_fwd"] += fwd
        beside["cpu_busy"] += busy
        after = eng["steps"].get(k + 1)
        if after is not None and after.prefill - (own or {}).get(k + 1, 0) > 0:  # the next step is a mixed step
            beside["cpu_next_mixed"] += 1
            beside["cpu_next_mixed_s"] += span
            if after.e0 is not None and after.e1 is not None:  # the call that launched it, inside the interval
                beside["cpu_next_launch"].append(max(0.0, min(st.w1, after.e1) - max(lo, after.e0)))
        return True
    f = min(span, max(fwd, 0.0))
    p = min(span - f, max(busy - fwd, 0.0))
    d = min(span - f - p, max(idle or 0.0, 0.0))
    acc["fwd"] += f
    acc["prep"] += p
    acc["idle"] += d
    acc["not_attributed"] += span - f - p - d
    beside["prep_" + launch_state(eng, k)] += p
    beside["fwd_by_step"][k] = f
    return True


def new_beside():
    out = dict.fromkeys(("no_g_line", "cpu_intervals", "cpu_next_mixed"), 0)
    out.update(dict.fromkeys(("cpu_fwd", "cpu_busy", "cpu_next_mixed_s") + tuple("prep_" + s for s in LAUNCH_STATES),
                             0.0))
    out["fwd_by_step"] = {}
    out["cpu_next_launch"] = []  # per interval of the row "engine CPU" whose next step is mixed: its launch call (s)
    return out


# ------------------------------------------------------------------------------------------------------------ a gap
def token_steps(occ, kf):
    """The steps that produced the request's tokens, in order: the step that ends the reading of its prompt, then
    each next step that holds it."""
    ks = [o[0] for o in occ]
    return ks[ks.index(kf):]


def cut_gap(eng, steps, own, gi, gap_s):
    """Rules (a) to (c) for the gap between tokens gi and gi + 1 of a request whose tokens came out of the given
    steps; own maps each step holding the request to its own prompt tokens read there. Returns (lines in s, beside,
    mixed steps [(k, holds the request)], a, b), or None when a step or a time is missing."""
    a, b = steps[gi], steps[gi + 1]
    first = eng["steps"].get(a)
    if first is None or first.w1 is None:
        return None
    acc, beside, mixed, lo = dict.fromkeys(A_KEYS, 0.0), new_beside(), [], first.w1
    for k in range(a + 1, b + 1):
        if not cut_interval(eng, k, lo, k in own, acc, beside, own):
            return None
        st = eng["steps"][k]
        lo = st.w1
        if st.prefill - own.get(k, 0) > 0:
            mixed.append((k, k in own))
    acc["after"] = gap_s - (lo - first.w1)
    return acc, beside, mixed, a, b


def request_gaps(r, client, engines):
    """What table A needs of request r: (None, reason) when it is set apart, else (dict, None) with its engine, its
    token steps, its own prompt tokens per step, its gaps (s) and the client's time of its first token."""
    i = r["i"]
    steps = r.get("steps") if r["flags"]["joined"] else None
    if not steps or steps["kf"] is None or r["t_send"] is None or r["ttft_s"] is None:
        return None, "not joined to its steps"
    if not r["server"] or at.whole(r["server"]["preemptions"]) != 0:
        return None, "preempted by the engine"
    gaps, n_out = at.client_value(client, "itls", i), at.whole(at.client_value(client, "output_lens", i))
    if not isinstance(gaps, list) or n_out is None or len(gaps) != n_out - 1 \
            or any(at.num(x) is None for x in gaps):
        return None, "its number of gaps is not its number of output tokens minus one"
    eng = engines[r["copy"]]
    occ = eng["entries"][r["number"]]
    ks = token_steps(occ, steps["kf"])
    if len(ks) != n_out:
        return None, "its steps after the prompt reading are not as many as its output tokens"
    return {"eng": eng, "steps": ks, "own": at.own_prefill(occ), "gaps": [float(x) for x in gaps],
            "t_first": r["t_send"] + r["ttft_s"]}, None


def token_order(info):
    """Check gap_order for one kept request: (tokens seen by the client before the result of their step was in hand,
    the smallest client time minus result time over its tokens, s); a missing step counts as a violation."""
    bad, least, c = 0, None, info["t_first"]
    for t, k in enumerate(info["steps"]):
        st = info["eng"]["steps"].get(k)
        if st is None or st.w1 is None:
            bad += 1
        else:
            slack = c - st.w1
            bad += slack < 0
            least = slack if least is None or slack < least else least
        if t < len(info["gaps"]):
            c += info["gaps"][t]
    return bad, least


# ---------------------------------------------------------------------------------------------------------- table A
def median_ms(values):
    """The median of times in s, in ms; None without a value."""
    return statistics.median(values) * 1e3 if len(values) else None


def new_columns(keys):
    """One population of cut items, kept as one array of seconds per line (a level holds hundreds of thousands of
    gaps)."""
    return {key: array.array("d") for key in keys}


def add_to(columns, lines):
    for key, col in columns.items():
        col.append(lines[key])


def table_rows(keys, total_key, chosen, others):
    """The rows of table A or B: for each line, its total over the chosen population (ms), its share of their sum
    (%), its median per item, then its median over each other population; the last row is the client's own
    measure."""
    whole = sum(chosen[total_key])
    rows = []
    for key in keys + (total_key,):
        total = sum(chosen[key])
        rows.append({"key": key, "total_ms": total * 1e3, "share_pct": 100.0 * total / whole if whole > 0 else None,
                     "median_ms": median_ms(chosen[key]),
                     "others_median_ms": [median_ms(pop[key]) for pop in others]})
    return rows


def level_gaps(res, client, engines):
    """Every gap of the level cut by the rule. Returns the kept requests (each with its longest gap's index), the
    requests set apart by reason, the columns of every gap and of the gaps over 40 ms, how many of each hold a mixed
    step, and the gap_order counts."""
    kept, apart = {}, {}
    order = {"tokens_before_result": 0, "requests": 0, "least_slack_ms": None, "tokens": 0}
    every, slow = new_columns(A_KEYS + ("gap",)), new_columns(A_KEYS + ("gap",))
    mixed = {"all": 0, "over_40": 0, "cpu_all": [0, 0, 0.0, array.array("d")],
             "cpu_over_40": [0, 0, 0.0, array.array("d")]}
    for r in res["requests"]:
        if r["tpot_s"] is None:  # not completed, or fewer than two output tokens: no gap
            continue
        info, reason = request_gaps(r, client, engines)
        cuts = []
        if info is not None:
            cuts = [cut_gap(info["eng"], info["steps"], info["own"], gi, g) for gi, g in enumerate(info["gaps"])]
            if any(c is None for c in cuts):
                info, reason = None, "a step or a time of a gap is missing"
        if info is None:
            apart.setdefault(reason, []).append(r["i"])
            continue
        bad, least = token_order(info)
        order["tokens"] += len(info["steps"])
        order["tokens_before_result"] += bad
        order["requests"] += bad > 0
        if least is not None and (order["least_slack_ms"] is None or least * 1e3 < order["least_slack_ms"]):
            order["least_slack_ms"] = least * 1e3
        for g, cut in zip(info["gaps"], cuts):
            lines = dict(cut[0], gap=g)
            add_to(every, lines)
            mixed["all"] += bool(cut[2])
            for name in ("cpu_all",) + (("cpu_over_40",) if g > GAP_SLOW_S else ()):
                mixed[name][0] += cut[1]["cpu_intervals"]
                mixed[name][1] += cut[1]["cpu_next_mixed"]
                mixed[name][2] += cut[1]["cpu_next_mixed_s"]
                mixed[name][3].extend(cut[1]["cpu_next_launch"])
            if g > GAP_SLOW_S:
                add_to(slow, lines)
                mixed["over_40"] += bool(cut[2])
        info["longest"] = max(range(len(info["gaps"])), key=info["gaps"].__getitem__)  # the first one on a tie
        kept[r["i"]] = info
    return kept, apart, every, slow, mixed, order


def long_gap(i, info):
    """The long gap of a kept request, cut again with everything the sentence and the notes need."""
    gi = info["longest"]
    lines, beside, mixed, a, b = cut_gap(info["eng"], info["steps"], info["own"], gi, info["gaps"][gi])
    return dict(lines, i=i, gap=info["gaps"][gi], j=gi, a=a, b=b, mixed=mixed, beside=beside, own=info["own"])


def reference_ratio(eng, k, refs):
    """((fwd of step k over its reference, the reference), None), or (None, the reason it has no reference)."""
    st = eng["steps"][k]
    if k not in eng["fwd"]:
        return None, "without_fwd"
    if not st.decode:
        return None, "without_answer"
    ref = refs.get(st.decode, (None,))[0]
    if ref is None:
        return None, "without_reference"
    return (eng["fwd"][k] / ref, ref), None


def step_tokens(st):
    """The tokens of a step in all: the plugin's count, else the prompt tokens read plus one per answer."""
    return st.tok if st.tok is not None else st.prefill + st.decode


def sentence_numbers(res, engines, long_gaps, n_gaps, mixed, lst):
    """Rule (e): the numbers of the measured sentence under table A; "_counted" is what the estimated block
    needs."""
    refs = res["answer_references"]
    with_mixed = [g for g in long_gaps if g["mixed"]]
    steps, counted, apart, over_graph = {}, {}, {}, 0
    for g in with_mixed:
        copy = res["requests"][g["i"]]["copy"]
        eng, big = engines[copy], False
        for k, holds in g["mixed"]:
            if not holds:
                continue
            st = eng["steps"][k]
            big = big or step_tokens(st) > NO_GRAPH_TOKENS
            steps[(copy, k)] = (st.prefill - g["own"].get(k, 0), st.decode)
            ratio, why = reference_ratio(eng, k, refs)
            if ratio is None:
                apart[(copy, k)] = why
            else:
                counted[(copy, k)] = ratio
        over_graph += big
    ratios = sorted(r for r, _ in counted.values())
    x = at.percentile(ratios, 50) if ratios else None
    others = sorted(p for p, _ in steps.values())
    return {"a": len(with_mixed), "m": lst["size"], "kept": len(long_gaps),
            "b_pct": 100.0 * mixed["all"] / n_gaps["all"] if n_gaps["all"] else None,
            "c_pct": 100.0 * mixed["over_40"] / n_gaps["over_40_ms"] if n_gaps["over_40_ms"] else None,
            "x": x, "x_rounded_down": None if x is None else at.tenth_down(x),
            "p": statistics.median(others) if others else None, "q": others[-1] if others else None,
            "r": statistics.median([d for _, d in steps.values()]) if steps else None, "s": over_graph,
            "distinct_mixed_steps": len(steps), "counted_in_x": len(counted),
            "apart": {w: sum(1 for v in apart.values() if v == w)
                      for w in ("without_fwd", "without_answer", "without_reference")},
            "mixed_steps_without_the_request": sum(1 for g in with_mixed for _, holds in g["mixed"] if not holds),
            "_counted": counted}


def estimated_block(long_gaps, res, counted):
    """Rule (f), never published: over the mixed steps counted in x, the part of the fwd counted in each gap that
    exceeds the reference; the rest of the fwd line is the answers' own work."""
    other, fwd_total = 0.0, sum(g["fwd"] for g in long_gaps)
    for g in long_gaps:
        copy = res["requests"][g["i"]]["copy"]
        for k, holds in g["mixed"]:
            if holds and (copy, k) in counted and k in g["beside"]["fwd_by_step"]:
                ratio, ref = counted[(copy, k)]
                other += min(g["beside"]["fwd_by_step"][k], max(0.0, ratio * ref - ref))
    return {"estimated": True, "published": False,
            "note": "ESTIMATED: the same step without the other prompts was not observed; the reference is the "
                    "median fwd of the level's steps without prompt reading that held the same number of answers.",
            "rows": [{"key": "other_prompt_reading", "total_ms": other * 1e3,
                      "share_of_fwd_pct": 100.0 * other / fwd_total if fwd_total > 0 else None},
                     {"key": "answers_own_work", "total_ms": (fwd_total - other) * 1e3,
                      "share_of_fwd_pct": 100.0 * (fwd_total - other) / fwd_total if fwd_total > 0 else None}],
            "fwd_line_total_ms": fwd_total * 1e3, "mixed_steps_counted": len(counted)}


def table_a(res, client, engines):
    """Table A, the sentence's numbers, what is said under the table, the estimated block and the gap_order
    counts."""
    lst = res["lists"]["tpot"]
    kept, apart, every, slow, mixed, order = level_gaps(res, client, engines)
    long_gaps = [long_gap(i, kept[i]) for i in lst["indexes"] if i in kept]
    chosen = new_columns(A_KEYS + ("gap",))
    for g in long_gaps:
        add_to(chosen, g)
    n_gaps = {"list": len(long_gaps), "over_40_ms": len(slow["gap"]), "all": len(every["gap"])}
    numbers = sentence_numbers(res, engines, long_gaps, n_gaps, mixed, lst)
    estimated = estimated_block(long_gaps, res, numbers.pop("_counted"))
    beside = {key: sum(g["beside"][key] for g in long_gaps) for key in new_beside()
              if key not in ("fwd_by_step", "cpu_next_launch")}
    launches = [x for g in long_gaps for x in g["beside"]["cpu_next_launch"]]
    in_list = set(lst["indexes"])
    table = {
        "m": lst["size"], "kept": len(long_gaps),
        "n40": sum(1 for i in lst["indexes"] if res["requests"][i]["tpot_s"] * 1e3 > TPOT_SLOW_MS),
        "set_apart_in_list": {reason: sum(1 for i in ids if i in in_list) for reason, ids in sorted(apart.items())},
        "set_apart_in_level": {reason: len(ids) for reason, ids in sorted(apart.items())},
        "gaps": n_gaps, "rows": table_rows(A_KEYS, "gap", chosen, [slow, every]),
        "engine_cpu_beside": {"intervals": beside["cpu_intervals"], "fwd_ms": beside["cpu_fwd"] * 1e3,
                              "busy_ms": beside["cpu_busy"] * 1e3, "next_step_mixed": beside["cpu_next_mixed"],
                              "next_step_mixed_ms": beside["cpu_next_mixed_s"] * 1e3,
                              "next_step_launch_ms": sum(launches) * 1e3,
                              "next_step_launch_median_ms": median_ms(launches)},
        "engine_cpu_in_level": {name: {"intervals": mixed[key][0], "next_step_mixed": mixed[key][1],
                                       "next_step_mixed_ms": mixed[key][2] * 1e3,
                                       "next_step_launch_ms": sum(mixed[key][3]) * 1e3,
                                       "next_step_launch_median_ms": median_ms(mixed[key][3])}
                                for name, key in (("over_40_ms", "cpu_over_40"), ("all", "cpu_all"))},
        "prep_by_launch_state_ms": {s: beside["prep_" + s] * 1e3 for s in LAUNCH_STATES},
        "intervals_without_g_line": beside["no_g_line"],
        "long_gaps": [{"i": g["i"], "copy": res["requests"][g["i"]]["copy"], "gap_ms": g["gap"] * 1e3, "j": g["j"],
                       "a": g["a"], "b": g["b"], "mixed_steps": [k for k, _ in g["mixed"]],
                       "lines_ms": {key: g[key] * 1e3 for key in A_KEYS}} for g in long_gaps]}
    return table, numbers, estimated, order


# ---------------------------------------------------------------------------------------------------------- table B
def first_token_lines(r, engines):
    """The lines of the time to the first token of one request (s), or None when it has no lines; the second value
    says whether its way back was negative (moved to "not attributed"); the last one is what is said beside."""
    if r["lines"] is None or r["ttft_s"] is None:
        return None, False, None
    eng = engines[r["copy"]]
    occ = eng["entries"][r["number"]]
    add = eng["adds"][r["number"]]
    k1, kf = r["steps"]["k1"], r["steps"]["kf"]
    own = at.own_prefill(occ)
    first, last = eng["steps"][k1], eng["steps"][kf]
    t1 = max(x for x in (first.e0, add["t"]) if x is not None)
    gpu1 = eng["gpu"].get(k1)
    if gpu1 is not None and eng["fwd"].get(k1) is not None and first.w0 is not None \
            and first.w1 - first.w0 >= at.WAIT_MIN_S:
        t1 = max(t1, first.w1 - gpu1[0])  # the step was behind the step before it on the GPU's stream
    acc = dict.fromkeys(B_KEYS, 0.0)
    acc["to_api"], acc["api"] = r["lines"]["routing_out"], r["lines"]["cpu_api"]
    acc["queue"] = t1 - add["i1"]
    beside, lo = new_beside(), t1
    for k in range(k1, kf + 1):
        if not cut_interval(eng, k, lo, k in own, acc, beside, own):
            return None, False, None
        lo = eng["steps"][k].w1
    acc["output"] = last.u1 - last.w1
    back = r["t_send"] + r["ttft_s"] - last.u1
    acc["back"] = max(back, 0.0)
    acc["ttft"] = r["ttft_s"]
    acc["not_attributed"] = acc["ttft"] - sum(acc[key] for key in B_KEYS if key != "not_attributed")
    return acc, back < 0, beside


def cpu_beside(besides):
    """What is said beside the row "engine CPU" over some requests: its intervals, the fwd and the busy of their
    steps (ms)."""
    return {"intervals": sum(b["cpu_intervals"] for b in besides),
            "fwd_ms": sum(b["cpu_fwd"] for b in besides) * 1e3, "busy_ms": sum(b["cpu_busy"] for b in besides) * 1e3}


def table_b(res, engines):
    """Table B: the time to the first token of the 1% slowest requests by time to first token, cut into lines."""
    lst = res["lists"]["ttft"]
    keys = B_KEYS + ("ttft",)
    chosen, slow, every, lines, negative = new_columns(keys), new_columns(keys), new_columns(keys), {}, 0
    besides = {}
    for r in res["requests"]:
        if r["ttft_s"] is None:
            continue
        acc, neg, beside = first_token_lines(r, engines)
        if acc is None:
            continue
        lines[r["i"]] = acc
        besides[r["i"]] = beside
        negative += neg
        add_to(every, acc)
        if acc["ttft"] * 1e3 > TTFT_SLOW_MS:
            add_to(slow, acc)
    for i in lst["indexes"]:
        if i in lines:
            add_to(chosen, lines[i])
    return {"m": lst["size"], "kept": len(chosen["ttft"]),
            "n450": sum(1 for i in lst["indexes"] if res["requests"][i]["ttft_s"] * 1e3 > TTFT_SLOW_MS),
            "requests": {"list": len(chosen["ttft"]), "over_450_ms": len(slow["ttft"]), "all": len(every["ttft"])},
            "without_lines_in_list": lst["size"] - len(chosen["ttft"]), "way_back_negative": negative,
            "requests_of_level": len(res["requests"]),
            "without_lines_in_level": len(res["requests"]) - len(every["ttft"]),
            "engine_cpu_beside": cpu_beside([besides[i] for i in lst["indexes"] if i in besides]),
            "engine_cpu_in_level": cpu_beside(list(besides.values())),
            "rows": table_rows(B_KEYS, "ttft", chosen, [slow, every])}


# ------------------------------------------------------------------------------------------- the mixed steps by size
def mixed_steps_by_size(engines, ranks):
    """Point 5: per step size T, the level's mixed steps of more than T / 2 and at most T tokens in all: their number
    and the 95th percentile of idle + busy (ms)."""
    groups, unmeasured = {t: [] for t in SIZES}, 0
    for g, eng in sorted(engines.items()):
        for k in ranks[g]:
            st = eng["steps"][k]
            if st.unknown or not st.prefill or not st.decode:
                continue
            if k not in eng["gpu"] or eng["gpu"][k][1] is None:
                unmeasured += 1
                continue
            tokens = step_tokens(st)
            for t in SIZES:
                if t / 2 < tokens <= t:
                    groups[t].append(eng["gpu"][k][0] + eng["gpu"][k][1])
    return {"sizes": [{"tokens": t, "steps": len(v),
                       "idle_plus_busy_p95_ms": at.percentile(sorted(v), 95) * 1e3 if v else None}
                      for t, v in groups.items()],
            "mixed_steps_without_a_measure": unmeasured}


# -------------------------------------------------------------------------------------------------------- the level
def level_rate(level, client):
    """The level's requests per second as step 2 writes it, the requests over the planned seconds; for a level
    without planned seconds, the requests after the first over the time between the first and the last send."""
    if at.num(level.get("seconds")):
        return level["num_prompts"] / level["seconds"], "planned"
    starts = sorted(x for x in (at.num(v) for v in client["start_times"]) if x is not None)
    if len(starts) < 2 or starts[-1] <= starts[0]:
        return None, "unknown"
    return (len(starts) - 1) / (starts[-1] - starts[0]), "client start times"


def analyse(level, client, engines, apis, slo, block_name):
    """Everything about one level: (the measured document, the estimated document)."""
    res = at.analyse_level(level, client, engines, apis, slo)
    a_of, _ = at.server_names(level["name"], engines, apis)
    ranks = at.level_ranks(engines, at.level_numbers(engines, a_of))
    rate, rate_from = level_rate(level, client)
    table, numbers, estimated, order = table_a(res, client, engines)
    checks = res["checks"] + res["event_checks"] + [at.check(
        "gap_order", order["tokens_before_result"] == 0,
        "%d of %d tokens of the kept requests reached the client before the result of their step (%d requests)" % (
            order["tokens_before_result"], order["tokens"], order["requests"]), "0", order)]
    ok = all(c["ok"] for c in checks)
    doc = {"written_by": "gap_tables.py", "block_folder": block_name,
           "level": level["name"], "kind": level.get("kind"), "requests": level["num_prompts"],
           "load_multiplier": level.get("sec_multiplier"), "rate_rps": rate, "rate_from": rate_from,
           "checks": [{k: c[k] for k in ("name", "ok", "count", "required")} for c in checks],
           "all_checks_hold": ok,
           "no_table_reason": None if ok else "a check fails (%s)" % ", ".join(c["name"] for c in checks
                                                                               if not c["ok"])}
    private = {"written_by": "gap_tables.py", "block_folder": block_name, "level": level["name"],
               "all_checks_hold": ok, "estimated_block": estimated if ok else None}
    if ok:
        doc.update({"table_a": table, "sentence": numbers, "table_b": table_b(res, engines),
                    "table_c": res["step_types"], "mixed_steps_by_size": mixed_steps_by_size(engines, ranks)})
    return at.finite(doc), at.finite(private)


def own_file(path):
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            return f.read(len(SIGNATURE)) == SIGNATURE
    except OSError:
        return False


def main(argv):
    args = [a for a in argv if a != "--all-levels"]
    if len(args) != 2 or any(a.startswith("--") for a in args):
        print("usage: python3 -I -B gap_tables.py <block folder> <output folder> [--all-levels]")
        return 2
    folder, out = args
    if not os.path.isdir(folder) or not os.path.isdir(out):
        print("gap_tables.py: not a folder: %s" % (folder if not os.path.isdir(folder) else out))
        return 2
    if os.path.realpath(out) == os.path.realpath(folder):
        print("gap_tables.py: the output folder must not be the block folder")
        return 2
    try:
        _, levels, clients, steps_files, finished_files = at.inventory(folder, "--all-levels" in argv)
        engines = {g: at.load_engine(os.path.join(folder, n), g) for n, g in steps_files}
        apis = [at.load_api(os.path.join(folder, n), g) for n, g in finished_files]
    except (at.InputError, OSError) as e:
        print("gap_tables.py: nothing written; the block folder lacks what the tables need:\n%s" % e)
        return 2
    paths = [os.path.join(out, "gap_tables_%s%s.json" % (lv["name"], end)) for lv in levels
             for end in ("", "_estimated")]
    refused = [p for p in paths if os.path.lexists(p) and (os.path.islink(p) or not own_file(p))]
    if refused:
        print("gap_tables.py: nothing written; not written by this program:\n" + "\n".join(refused))
        return 2
    slo, block_name, code = at.read_limits(folder), os.path.basename(os.path.normpath(folder)), 0
    for lv, (measured_path, private_path) in zip(levels, zip(paths[0::2], paths[1::2])):
        doc, private = analyse(lv, clients[lv["name"]], engines, apis, slo, block_name)
        for path, d in ((measured_path, doc), (private_path, private)):
            with open(path, "w", encoding="utf-8") as f:
                f.write(json.dumps(d, indent=1, allow_nan=False) + "\n")
        print("level %s:" % lv["name"])
        for c in doc["checks"]:
            print("  %-18s %s: %s (required %s)" % (c["name"], "holds" if c["ok"] else "FAILS", c["count"],
                                                    c["required"]))
        if doc["all_checks_hold"]:
            n = doc["sentence"]
            print("  table A: %d gaps of the list (m = %d), %d of them on a mixed step; x = %s; table B: %d requests"
                  % (doc["table_a"]["kept"], n["m"], n["a"], n["x_rounded_down"], doc["table_b"]["kept"]))
        else:
            print("  no table: %s" % doc["no_table_reason"])
            code = 2
    print("written: %s" % ", ".join(os.path.basename(p) for p in paths))
    print("exit code %d" % code)
    return code


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
