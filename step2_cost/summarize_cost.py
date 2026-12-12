"""serve-ladder step2_cost: the tables and sentences of step 2, computed from the run folders of the containers (copies
of the volume serve-ladder-results, runs/<run_id>/), or from their publishable copy, the white list written by
public_copy.py (run_summary.json and a block_summary.json per block in place of the run's files, and the result files
of the long levels that count, reduced), on which they are made again before any publication, byte for byte; never
typed by hand.

In short: from the records of step 2's two machines (data/step2/ in this repository), the program finds the
published load (the heaviest load that held in every run and is lighter than every load that failed in a run),
counts for each run the requests over each of the two limits, computes the cost per million tokens from each
machine's price per second, and writes the tables and sentences that docs/step2_cost.md shows. What follows is the
full rule, case by case. Its letters and names (the loads L, Lp, Lpp and H; the checks C1 and C2; the blocks'
names) are those of the records: docs/data.md lists them.

The containers, numbered in the order of their starts: machine 1 (a search block, then margin blocks, then exit
blocks), machine 2 (margin blocks, the last of them ending with the gap, then exit blocks), and the door's container
(exit blocks only); their kind is read from their schedule. The blocks read are those of kind search, margin and exit;
a block of another kind is not read, but broken twice it still gives P1b, as any block does. A block read is named by
its kind and its rank among the blocks of that kind in its container's schedule ("search 1", "margin 1", "margin 2",
"exit 1": block_names); a run folder holds it under its place in the schedule, a publishable copy under its name.
A run is a counted long level of a finished block: in a search block, the last valid attempt of each speed; in a
margin or exit block, every valid level. A level is valid when it has no error (the plugin's proof line included), its
client was on time and its client exited 0; it holds by the early-stopping rule (MLPerf's, search.py), counted request
by request from its result file, whose times are read to the nanosecond, the step of the client's clock, its
start_times counted from the level's first request (client_times). The warm-up, the fingerprint level (fingerprint_*),
the 120 s search levels, the levels of a failed attempt and the gap's random-token levels never count (random tokens
are another traffic).
Before anything is read: every finished block has its check_report.json (check_bench.py) and every counted level is C1
and C2 there; otherwise the program refuses.
The published load, over machine 1's search runs, the margin's runs and the gap's text runs: the heaviest of the
margin's loads L, Lp and Lpp (smallest m) held in all its runs and lighter than every load that failed in at least one
run; otherwise P1b, with the first reason that applies: a block broke twice on a container; machine 1's search gave no
limit ("the search found none"); the lightest load of the margin failed in at least one run; else no P1b, and a note
(a run failed lighter than the margin's lightest load, which held in all its runs).
Its fields: {rate}, the requests of a long level at that load over its duration, rounded down to 0.1; {cost}, the
container's price per second (its bill over its time, rounded to 7 decimals: the price the "Machines:" line publishes
and the copy holds) x 10^6 / the output tokens per second of the run, the highest over the runs at that load, rounded
up to the cent ({cost_all}: input and output tokens); {n}, the margin's runs at that load; {k}, the containers with a
run in {n}; {lo}..{hi} and {lo2}..{hi2}, the range of the requests over 40 ms per output token and over 450 ms to the
first token in those runs ("{lo} to {hi}", one number when both ends are equal); {allowed}, the early-stopping rule's
threshold for their requests; the load one step heavier: H for L, L for Lp, Lp for Lpp; {k_h} of {n_h}, the margin's
runs at it that held, of the margin's runs at it. The slow requests, next to the
figure: over the margin's runs of both loads, the output tokens of the requests over 40 ms per output token
(search.count_over's definition) and the requests over 450 ms to the first token; the token budget per step the
servers ran with, read in their logs (vLLM's scheduler line; one value, or the program refuses); per load, the p99 of
each run (the client's percentile, numpy's "linear", written out: percentile; rounded up to 0.1 ms), the input and
output tokens per second of the two GPUs (rounded down) and the most requests in flight at one instant (from the
client's start times and latencies: in_flight_max, not vLLM's count per second). The band: 100 to 2,000 output tokens
per second and per GPU in every run at the published load, or the program refuses. Every run of the margin is listed
with its machine, block (a margin block's rank on its machine; an exit block's name), load, requests per second, and
requests over each limit; under that table, the sentence on the early-stopping rule against the p99 (rule_sentence).
The figure's table gives the cost of all tokens first, as the sentence of the figure does. The "Machines:" line: each
machine's run and its price per second (rounded to 7 decimals). The line after it: the vLLM version, the router's
version, and the first 8 characters of the md5 of the trace and of the text sets' description (meta.json). The quality
line names the step 1 verdict given and its md5: its publishable version (step1_quality/public_verdict.py).
The gap: the four long levels at L of the gap block (random tokens, texts, texts, random tokens): per level, the
requests over each limit, the mean time per output token and the mean time to first token (from the client's
per-request results, as check_bench.py), the output tokens per second (a control: within 0.2 % in each kind, random
tokens against random tokens and texts against texts, otherwise a note: re-read the bench; between the kinds it
follows the time per token, which the gap measures); the sentence: the real text "slower" or "faster" when both
random-token levels are on the same side of both text levels, their mean times per output token compared as the gap
table writes them (to 0.01 ms), otherwise "in no consistent order"; {pct}: the largest of these four times over the
smallest, minus 1, in whole percent rounded up; the sentence is written when the two kinds' counts of slow requests
overlap, otherwise a note.
Not published, written on stderr as notes: on the run folders, the requests C1 reports as other outliers in the runs
read; the gap's control; no margin sentence when the runs at the published load are on one machine
only (half of them on each machine), or when the margin has no run one step heavier; no P1b when no reason applies;
the sentence under the table of runs when it can say the rule only, or nothing.
Refused (the program stops with a message): a container that did not end, or was started again by Modal, or has a
block cut, by its time or for lack of text sets; settings whose SLO is not 450 ms and 40 ms; a
setup other than nvidia-nvfp4-2x1 or more than one; a schedule of no known kind (no search, margin or exit block);
containers not given in the order of their start, or whose kinds do not follow machine 1 (once), machine 2, then the
door's; containers whose code (on the run folders, the md5 of the launcher's files each container records), vLLM
version, router version, trace or text sets differ, or whose other settings differ
(on the run folders: all but those each container has of its own, WRITTEN; on the copies: those the copy keeps, the
server's and the client's options, the loads, the number of requests, the trace, the text sets), or whose margin loads
are not machine 1's; on the run folders, a counted run whose recorded verdict is not the one the holding rule gives
here (search.py); run folders and copies given together;
a copy given as another machine than its own, or whose blocks are not named by their kind and rank (on copies, the
checks of the container's end, restart, cut blocks and order of the starts were made by public_copy.py on the run
folders); a finished block without its summary.json or check_report.json; a counted level without its result file or
not C1 and C2; a block that is neither finished, nor failed twice, nor skipped; the band; no counted run that failed
while machine 1's search gave margin loads (it gives them only after a failed long level at H, search.py: the folders
contradict each other); a folder that holds both state.json or settings.json and run_summary.json; a step 1 verdict
that holds internal fields (give its publishable version); servers that do not all name one token budget per step.
Usage: python3 -I -B summarize_cost.py <prices.json> <step 1 verdict.json> <container 1 folder> [<container 2> ...]
  prices.json: {"<run_id>": {"usd": <the container's bill, from modal billing report>}} (not read on the copies,
  which hold the price per second: an empty file, {}, will do)
"""
import datetime
import hashlib
import json
import math
import os
import re
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import search  # noqa: E402  (the holding rule, the same as the search's)

COPY_RUN = "run_summary.json"  # the publishable copy (public_copy.py): one per container, in place of its run files
COPY_BLOCK = "block_summary.json"  # and one per block, in place of summary.json, check_report.json and the logs
TIME_DECIMALS = 9  # the client's times, read to the nanosecond, the step of its clock (client_times)
PRICE_DECIMALS = 7  # the price per second, rounded
SETUP = "nvidia-nvfp4-2x1"
SLO = {"ttft": 450, "tpot": 40}
BAND = (100, 2000)  # output tokens per second and per GPU at the published load
GPUS = 2
# the launcher's files, whose md5 each container records in its state.json (compared between the run folders)
CODE = ("modal_cost.py", "search.py", "modal_bench.py", "kernels.py", "nemo_eval_core.py", "hybrid_trace.py")
VLLM = re.compile(r"Initializing a V1 LLM engine \(v([0-9][0-9a-z.+]*)\)")
SCHEDULER = re.compile(r"Chunked prefill is enabled with max_num_batched_tokens=(\d+)\.")  # vLLM's scheduler
SERVER_LOG = re.compile(r"^server_\d+\.log$")
# what step1_quality/verdicts.py keeps for itself (its INTERNAL), never in the verdict given here
VERDICT_INTERNAL = ("requests_sent_again", "phrases.status")
P1 = ("{setup} sustains {rate} requests/s within the SLO under the early-stopping rule (p99 TTFT <= 450 ms, "
      "p99 TPOT <= 40 ms), at ${cost_all} per million tokens, input and output (${cost} per million output tokens).")
MARGIN = ("At {rate} requests/s, {setup} held the SLO in all {n} runs on {k} machines (requests over 40 ms per output "
          "token: {tpot}; over 450 ms to the first token: {ttft}; {allowed} allowed for each); one step "
          "heavier, at {rate_h} requests/s, in {k_h} of {n_h}.")
SPAN = "{lo} to {hi}"  # one number when both ends are equal
P1B = "{setup}: no limit established ({reason})."
BROKE = "a block broke twice on machine {k}"
NO_LIMIT = "the search found none"
MARGIN_FAIL = "it failed in at least one run at the lightest load of its margin"
GAP = ("Real text or random tokens: on one server start, two runs of each gave about the same number of slow "
       "requests, and a mean time per output token within {pct}% (real text slightly {speed}). Every other figure of "
       "this project uses real text.")
GAP_NONE = ("Real text or random tokens: on one server start, two runs of each gave about the same number of slow "
            "requests, and a mean time per output token within {pct}%, in no consistent order. Every other figure of "
            "this project uses real text.")
SPEED = {"lower": "slower", "higher": "faster"}  # {speed} of the real text, by the side of the random tokens
K_WORDS = {2: "two", 3: "three", 4: "four"}  # {k} in words
GAP_MS = "%.2f"  # the gap table's mean time per output token (ms); the gap sentence compares these
RUNS_HEAD = ("| machine | block | load (m) | requests/s | held | over 40 ms per output token | over 450 ms to the "
             "first token |")
QUALITY = "Quality: step 1's {file} (md5 {md5})."  # the verdict file given, its publishable version
MACHINE = "machine {k} {run_id} (${price} per second, rounded to 7 decimals)"
PROVENANCE = "vLLM {vllm}; vllm-router {router}; trace {trace}; text sets meta {texts}."  # the line after it
FIGURE_HEAD = ("| setup | max_rate_within_slo_rps | cost_per_m_tokens_usd | cost_per_m_output_tokens_usd | quality "
               "(step 1) |")  # all tokens first, as in P1
# under the table of runs: the early-stopping rule against the p99
RULE = ("With {n} requests per run{others}, the early-stopping rule allows {allowed} requests over each limit "
        "({share}%), about the {pct}th percentile rather than the 99th{failed}.")
RULE_OTHER = "{n} at {rate} requests/s"  # the other loads, in parentheses after {n}, joined by "; "
RULE_FAILED = (": the {count} runs that failed at {rate} requests/s had their p99 time per output token under 40 ms, "
               "but {overs} requests over it")
RULE_FAILED_ONE = (": the run that failed at {rate} requests/s had its p99 time per output token under 40 ms, but "
                   "{overs} requests over it")
# next to the figure, two sentences and a table on the slow requests of the runs listed
SHORT = 5  # the answers of 5 tokens or fewer
SLOW = ("In the {runs} runs listed above, every request over 40 ms per output token had {tokens} output tokens "
        "({short} of {slow} had 5 or fewer), and {ttft}.")
SLOW_NONE = "In the {runs} runs listed above, no request was over 40 ms per output token, and {ttft}."
TTFT_NONE = "no request took over 450 ms to the first token"
TTFT_ONE = "1 request took over 450 ms to the first token"
TTFT_MANY = "{n} requests took over 450 ms to the first token"
STEP_BUDGET = ("The server keeps vLLM's default token budget per step on B200 (max_num_batched_tokens, {budget} "
               "tokens); smaller budgets are measured in step 4.")
SLOW_HEAD = ("| requests/s | runs | p99 time to first token, per run (ms) | p99 time per output token, per run (ms) | "
             "input tokens/s (two GPUs) | output tokens/s (two GPUs) | requests in flight at once (two GPUs), at "
             "most |")
READ = ("search", "margin", "exit")  # the kinds of blocks read
KIND_ORDER = {"machine1": 0, "machine2": 1, "door": 2}
MARGIN_ROLES = ("margin", "exit")  # the roles of the runs the published counts and tables read
WRITTEN = ("name", "purpose", "timeout_s", "schedule", "margin_loads", "door_open")  # each container's own settings


def refuse(message):
    raise SystemExit("summarize_cost.py: " + message)


def down(x, step=0.1):
    return math.floor(round(x / step, 6)) * step


def up(x, step=0.01):
    return math.ceil(round(x / step, 6)) * step


def whole_up(fraction):
    return int(math.ceil(round(fraction * 100, 6)))


def span(lo, hi):
    """A range of requests over a limit: "3 to 9", or one number when both ends are equal ("0"); with the thousands'
    comma, as every number of the tables that can pass 999 ("1,234")."""
    return "{:,}".format(lo) if lo == hi else SPAN.format(lo="{:,}".format(lo), hi="{:,}".format(hi))


def span_tenths(values):
    """A range of times in ms written to 0.1 ms, each rounded up (never in our favour), one number when both ends
    are equal; the thousands' comma past 999."""
    lo, hi = ("{:,.1f}".format(up(x, 0.1)) for x in (min(values), max(values)))
    return lo if lo == hi else SPAN.format(lo=lo, hi=hi)


def percentile(values, q):
    """numpy's percentile with its default method, "linear" (the client's p99, vllm bench serve), written out."""
    a = sorted(values)
    pos = (len(a) - 1) * q / 100.0
    lo, hi = int(math.floor(pos)), int(math.ceil(pos))
    return a[lo] + (a[hi] - a[lo]) * (pos - lo)


def in_flight_max(starts, latencies):
    """The most requests in flight at one instant, each from its start to its end (start + latency, the client's
    times), an end before a start at the same instant (not vLLM's count per second, a ceiling)."""
    now = most = 0
    for _, change in sorted([(s, 1) for s in starts] + [(s + lat, -1) for s, lat in zip(starts, latencies)]):
        now += change
        most = max(most, now)
    return most


def client_times(result):
    """A client's result file with its times as the tables read them and as the publishable copy holds them
    (public_copy.py): start_times counted from the level's first request (the client's clock has no meaning of its
    own), and every time (ttfts, latencies, start_times, duration) rounded to the nanosecond, the step of that clock.
    The run folders and their copy then give the same numbers."""
    out = dict(result)
    starts = result.get("start_times")
    if isinstance(starts, list) and starts:
        first = min(starts)
        out["start_times"] = [round(x - first, TIME_DECIMALS) for x in starts]
    for key in ("ttfts", "latencies"):
        if isinstance(result.get(key), list):
            out[key] = [round(x, TIME_DECIMALS) for x in result[key]]
    if "duration" in result:
        out["duration"] = round(result["duration"], TIME_DECIMALS)
    return out


def has_field(obj, path):
    """Whether a JSON object holds a field, by its dotted path ("phrases.status")."""
    for key in path.split("."):
        if not isinstance(obj, dict) or key not in obj:
            return False
        obj = obj[key]
    return True


def quality_from(verdict):
    """The quality next to the cost: step 1's verdict, its judged tests and their verdicts, in the order of step 1's
    sentences (MMLU-Pro, then GPQA Diamond). The verdict given is the measure's, in its publishable version
    (step1_quality/public_verdict.py), without the fields verdicts.py keeps for itself."""
    if verdict.get("pass") != "measure" or verdict.get("failed_checks"):
        refuse("step 1's verdict.json is not the measure's, or has failed checks")
    inside = [k for k in VERDICT_INTERNAL if has_field(verdict, k)]
    if inside:
        refuse("step 1's verdict holds internal fields (%s): give its publishable version, written by "
               "step1_quality/public_verdict.py" % ", ".join(inside))
    tests = verdict.get("tests") or {}
    names = {"mmlu_pro": "MMLU-Pro", "gpqa": "GPQA Diamond"}
    order = sorted(tests, key=lambda t: (list(names).index(t) if t in names else len(names), t))
    parts = ["%s %s" % (names.get(t, t), tests[t]["verdict"]) for t in order]
    return "; ".join(parts + ["IFBench no verdict" if (verdict.get("ifbench") or {}).get("verdict") is None
                              else "IFBench %s" % verdict["ifbench"]["verdict"]])


# --- the core, on plain data (tested by test_summarize_cost.py) -------------------------------------------------------
# a container: {"k", "run_id", "kind", "price_per_s", "broke_twice" (bool), "loads" (margin loads or None),
#               "passes": [run, ...]}
# a run: {"k", "block" (its block's name: "margin 2"), "role" (search, margin, exit, gap), "traffic" (texts or random),
#         "m", "holds", "completed", (from the folders: "folder", its block's folder, and "name", its level's name)
#         "over_tpot", "over_ttft", "rate", "out_tps", "in_tps", "mean_tpot_ms", "mean_ttft_ms", "p99_ttft_ms",
#         "p99_tpot_ms", "in_flight", "slow_outs" (the output tokens of each request over 40 ms per output token),
#         "budgets" (the token budget per step each server of its block names, or None)}

def counted(machines):
    """Every run that counts for the published load (the gap's random-token runs left out)."""
    return [p for mc in machines for p in mc["passes"] if p["traffic"] == "texts"]


def margin_runs(machines):
    """The runs the published counts, tables and margin sentence read: the margin's (margin and exit blocks), never a
    search or gap run."""
    return [p for p in counted(machines) if p["role"] in MARGIN_ROLES]


def machine1_loads(machines):
    return machines[0].get("loads") if machines and machines[0]["kind"] == "machine1" else None


def published(machines):
    """(published m, None), or (None, the P1b reason), or (None, None) when no reason applies."""
    for mc in machines:
        if mc["broke_twice"]:
            return None, BROKE.format(k=mc["k"])
    runs = counted(machines)
    failed = [p["m"] for p in runs if p["holds"] is False]
    loads = machine1_loads(machines)
    if loads is None:  # machine 1's search gave no limit
        return None, NO_LIMIT
    if not failed:  # machine 1's search gives margin loads only after a failed long level at H (search.py)
        refuse("no counted run failed, yet machine 1's search gave margin loads, which it gives only after a failed "
               "long level at H (search.py): the folders contradict each other; nothing is read")
    held = {}
    for p in runs:
        held.setdefault(p["m"], []).append(p["holds"])
    lightest_fail = max(failed)
    ladder = (loads["L"], loads["Lp"], loads["Lpp"])  # only one of the margin's loads is published
    candidates = [m for m, hs in held.items() if all(hs) and m > lightest_fail and m in ladder]
    if candidates:
        return min(candidates), None
    margin = [m for m in (loads["Lpp"], loads["Lp"]) if any(p["m"] == m and p["role"] in ("margin", "exit")
                                                            for p in runs)]
    if margin and any(p["m"] == margin[0] and p["holds"] is False for p in runs):
        return None, MARGIN_FAIL
    return None, None  # a run failed lighter than the margin's lightest load, which held in all its runs (search.py
    # gives no margin loads after such a search)


def runs_at(machines, m):
    """{n} and {n_h}: the margin's runs at the load."""
    return [p for p in margin_runs(machines) if p["m"] == m]


def heavier_load(machines, m):
    """The load one step heavier than the published one: H for L, L for Lp, Lp for Lpp."""
    loads = machine1_loads(machines)
    return {loads["L"]: loads["H"], loads["Lp"]: loads["L"], loads["Lpp"]: loads["Lp"]}.get(m) if loads else None


def costs(machines, m):
    """The published costs: the highest over every run at the load (output tokens, then all tokens)."""
    price = {mc["k"]: mc["price_per_s"] for mc in machines}
    runs = [p for p in counted(machines) if p["m"] == m]
    return (max(up(price[p["k"]] * 1e6 / p["out_tps"]) for p in runs),
            max(up(price[p["k"]] * 1e6 / (p["out_tps"] + p["in_tps"])) for p in runs))


def margin_fields(machines, m):
    runs = runs_at(machines, m)
    h = heavier_load(machines, m)
    runs_h = runs_at(machines, h) if h is not None else []
    allowed = sorted({search.mlperf_max_over(p["completed"]) for p in runs})
    return {"n": len(runs), "k": len({p["k"] for p in runs}), "lo": min(p["over_tpot"] for p in runs),
            "hi": max(p["over_tpot"] for p in runs), "lo2": min(p["over_ttft"] for p in runs),
            "hi2": max(p["over_ttft"] for p in runs), "allowed": allowed[0], "allowed_all": allowed,
            "m_h": h, "rate_h": down(runs_h[0]["rate"]) if runs_h else None,
            "k_h": sum(1 for p in runs_h if p["holds"]), "n_h": len(runs_h)}


def gap_sentence(levels):
    """(sentence, side of the random tokens) from the four gap levels in their order (random, texts, texts, random),
    their mean times per output token compared as the gap table writes them (GAP_MS), so that the table shows what
    the sentence says; {pct}: the largest of these times over the smallest, minus 1, in whole percent rounded up
    (1 at least)."""
    r = [float(GAP_MS % x["mean_tpot_ms"]) for x in levels if x["traffic"] == "random"]
    t = [float(GAP_MS % x["mean_tpot_ms"]) for x in levels if x["traffic"] == "texts"]
    if len(r) != 2 or len(t) != 2:
        return None, None
    pct = max(1, whole_up(max(r + t) / min(r + t) - 1))
    side = "lower" if max(r) < min(t) else ("higher" if min(r) > max(t) else None)
    if side is None:
        return GAP_NONE.format(pct=pct), None
    return GAP.format(pct=pct, speed=SPEED[side]), side


def same_slow(levels):
    """The gap sentence says "about the same number of slow requests": true when, for each limit, the counts of the
    random-token runs and those of the text runs overlap (17 and 12 against 17 and 13)."""
    for key in ("over_tpot", "over_ttft"):
        r = [x[key] for x in levels if x["traffic"] == "random"]
        t = [x[key] for x in levels if x["traffic"] == "texts"]
        if not r or not t or max(r) < min(t) or max(t) < min(r):
            return False
    return True


def throughput_control(levels):
    """The output throughput within 0.2 % in each kind of the gap's levels (random tokens against random tokens,
    texts against texts); between the kinds it moves with the time per token, which the gap measures."""
    kinds = {}
    for x in levels:
        kinds.setdefault(x["traffic"], []).append(x["out_tps"])
    return bool(kinds) and all(max(tps) / min(tps) - 1 <= 0.002 for tps in kinds.values())


def sentences(machines):
    m, reason = published(machines)
    if m is None:
        return ([P1B.format(setup=SETUP, reason=reason)] if reason else []), None
    cost, cost_all = costs(machines, m)
    rate = down([p for p in counted(machines) if p["m"] == m][0]["rate"])  # the same in every run at m
    out = [P1.format(setup=SETUP, rate="%.1f" % rate, cost="%.2f" % cost, cost_all="%.2f" % cost_all)]
    f = margin_fields(machines, m)
    if f["n"] and f["rate_h"] is not None and f["k"] >= 2:  # half the runs on each machine
        out.append(MARGIN.format(rate="%.1f" % rate, setup=SETUP, n=f["n"], k=K_WORDS.get(f["k"], f["k"]),
                                 tpot=span(f["lo"], f["hi"]), ttft=span(f["lo2"], f["hi2"]), allowed=f["allowed"],
                                 rate_h="%.1f" % f["rate_h"], k_h=f["k_h"], n_h=f["n_h"]))
    return out, m


def slow_lines(machines):
    """Next to the figure, over the margin's runs of both loads (the runs listed): the sentence on the requests over
    40 ms per output token (their output tokens) and over 450 ms to the first token; the sentence on the token budget
    per step (one value named by every server of their blocks, or the program refuses); the table per load: the p99 of
    each run, the input and output tokens per second of the two GPUs, the most requests in flight at one instant.
    Returns (sentences, table lines)."""
    runs = margin_runs(machines)
    slow = [n for p in runs for n in p["slow_outs"]]
    late = sum(p["over_ttft"] for p in runs)
    ttft = TTFT_NONE if late == 0 else TTFT_ONE if late == 1 else TTFT_MANY.format(n="{:,}".format(late))
    first = SLOW.format(runs=len(runs), tokens=span(min(slow), max(slow)), short="{:,}".format(sum(
        1 for n in slow if n <= SHORT)), slow="{:,}".format(len(slow)), ttft=ttft) if slow else SLOW_NONE.format(
        runs=len(runs), ttft=ttft)
    budgets = [x for p in runs for x in p["budgets"]]
    if not runs or not all(p["budgets"] for p in runs) or None in budgets or len(set(budgets)) != 1:
        refuse("the servers of the published runs do not all name one token budget per step in their logs (machine, "
               "block: budgets, %s); nothing is published"
               % "; ".join(sorted({"%d, %s: %s" % (p["k"], p["block"], p["budgets"]) for p in runs})))
    table = [SLOW_HEAD, "|---|---|---|---|---|---|---|"]
    for m in sorted({p["m"] for p in runs}):
        at = [p for p in runs if p["m"] == m]
        if any(p[key] is None for p in at for key in ("p99_ttft_ms", "p99_tpot_ms", "in_flight")):
            refuse("a published run at m %g lacks a p99 or the client's start times" % m)
        tps = [(int(down(p["in_tps"], 1)), int(down(p["out_tps"], 1))) for p in at]
        table.append("| %.1f | %d | %s | %s | %s | %s | %s |" % (
            down(at[0]["rate"]), len(at), span_tenths([p["p99_ttft_ms"] for p in at]),
            span_tenths([p["p99_tpot_ms"] for p in at]), span(min(x for x, _ in tps), max(x for x, _ in tps)),
            span(min(y for _, y in tps), max(y for _, y in tps)),
            span(min(p["in_flight"] for p in at), max(p["in_flight"] for p in at))))
    return [first, STEP_BUDGET.format(budget="{:,}".format(budgets[0]))], table


def and_list(items):
    """"27", "27 and 26", "27, 26 and 25"."""
    return items[0] if len(items) == 1 else "%s and %s" % (", ".join(items[:-1]), items[-1])


def rule_sentence(machines, m):
    """Under the table of runs: (sentence, note). The requests of a run (at the published load, or at the
    margin's lightest load when none is published; then, in parentheses, at the other loads, when they differ), the
    requests over each limit the early-stopping rule allows them, their share and the percentile it comes to; then,
    when every failed run had its p99 time per output token under 40 ms and no more requests over 450 ms to the first
    token than allowed, those runs, their loads and their requests over 40 ms. Runs whose allowances differ: no
    sentence, a note; failed runs not all of that kind: the first part only, a note."""
    runs = margin_runs(machines)
    if not runs:
        return None, None
    sizes = {}
    for p in runs:
        sizes.setdefault(p["m"], []).append(p["completed"])
    allowed = {search.mlperf_max_over(n) for ns in sizes.values() for n in ns}
    if len(allowed) != 1:
        return None, ("no sentence under the table of runs: its runs are allowed different numbers of requests over "
                      "a limit (%s)" % sorted(allowed))
    allowed = allowed.pop()
    main = m if m in sizes else max(sizes)
    rate = {x: down([p for p in runs if p["m"] == x][0]["rate"]) for x in sizes}
    n = span(min(sizes[main]), max(sizes[main]))
    others = "; ".join(RULE_OTHER.format(n=span(min(sizes[x]), max(sizes[x])), rate="%.1f" % rate[x])
                       for x in sorted(sizes, reverse=True) if x != main
                       and span(min(sizes[x]), max(sizes[x])) != n)
    share = 100.0 * allowed / min(sizes[main])
    failed = [p for p in sorted(runs, key=lambda p: (p["k"], block_key(p["block"]), p["m"])) if p["holds"] is False]
    plain = [p for p in failed if p["p99_tpot_ms"] is not None and p["p99_tpot_ms"] < SLO["tpot"]
             and p["over_ttft"] <= allowed]
    tail, note = "", None
    if failed and len(plain) == len(failed):
        overs = and_list(["{:,}".format(p["over_tpot"]) for p in failed])
        rates = and_list(["%.1f" % rate[x] for x in sorted({p["m"] for p in failed}, reverse=True)])
        tail = (RULE_FAILED_ONE.format(rate=rates, overs=overs) if len(failed) == 1 else
                RULE_FAILED.format(count=K_WORDS.get(len(failed), len(failed)), rate=rates, overs=overs))
    elif failed:
        note = ("the sentence under the table of runs says the rule only: of its %d failed runs, %d had their p99 time "
                "per output token under 40 ms and no more requests over 450 ms than allowed"
                % (len(failed), len(plain)))
    return RULE.format(n=n, others=" (%s)" % others if others else "", allowed=allowed,
                       share="{:.3g}".format(share), pct="%.1f" % (100.0 - share), failed=tail), note


# --- reading the run folders ------------------------------------------------------------------------------------

def _seconds(a, b):
    f = "%Y-%m-%d %H:%M:%S"
    return (datetime.datetime.strptime(b, f) - datetime.datetime.strptime(a, f)).total_seconds()


def block_names(schedule, kinds=None):
    """{place in the schedule: name} of the blocks read (or of the kinds given): a block's kind and its rank among
    the blocks of that kind ("search 1", "margin 1", "margin 2", "exit 1")."""
    kinds = READ if kinds is None else kinds
    names, rank = {}, {}
    for b, spec in enumerate(schedule):
        if spec["kind"] in kinds:
            rank[spec["kind"]] = rank.get(spec["kind"], 0) + 1
            names[b] = "%s %d" % (spec["kind"], rank[spec["kind"]])
    return names


def block_key(name):
    """A block's name as a sort key: its kind's place in READ, then its rank."""
    kind, rank = name.split()
    return READ.index(kind), int(rank)


def block_cell(name):
    """The "block" column of the table of runs: a margin block's rank ("3"), an exit block's name ("exit 1")."""
    kind, rank = name.split()
    return rank if kind == "margin" else name


def block_folder(name, setup):
    """A block's folder in a publishable copy: its name and its setup ("margin_1_<setup>")."""
    return "%s_%s" % (name.replace(" ", "_"), setup)


def copy_name(run_id, name, want, kind):
    """A publishable copy names each block by its kind and its rank (block_names): another name is refused, and so is
    a block of a kind that is not read."""
    if want is None or name != want:
        refuse("%s: a block of its copy is named %r, not by its kind and its rank (%s)"
               % (run_id, name, want or "a kind that is not read: %s" % kind))


def container_kind(settings):
    """The container's kind, from its schedule: a search block, machine 1; exit blocks only, the door's; margin
    blocks without a search block, machine 2; no block of those kinds: refused."""
    kinds = [b["kind"] for b in settings["schedule"]]
    if "search" in kinds:
        return "machine1"
    if kinds and set(kinds) == {"exit"}:
        return "door"
    if "margin" in kinds:
        return "machine2"
    refuse("%s: a schedule of no known kind: %s" % (settings.get("name"), kinds))


def _load_json(path, what):
    if not os.path.exists(path):
        refuse("%s is missing" % what)
    with open(path) as f:
        return json.load(f)


def read_run(folder):
    """(state, settings, copy): the run folder's state.json and settings.json, copy False; or the publishable copy's
    run_summary.json (public_copy.py), its "state" and its "settings", copy True. A folder that holds both is
    refused."""
    raw = [n for n in ("state.json", "settings.json") if os.path.exists(os.path.join(folder, n))]
    if raw and os.path.exists(os.path.join(folder, COPY_RUN)):
        refuse("%s holds both %s and %s: a run folder or its publishable copy, not both"
               % (folder, ", ".join(raw), COPY_RUN))
    if os.path.exists(os.path.join(folder, COPY_RUN)):
        run = _load_json(os.path.join(folder, COPY_RUN), "%s/%s" % (folder, COPY_RUN))
        return run["state"], run["settings"], True
    state, settings = (_load_json(os.path.join(folder, n), "%s/%s" % (folder, n)) for n in ("state.json",
                                                                                           "settings.json"))
    return state, settings, False


def listed(state, settings, copy):
    """The blocks of the schedule, in order: (name, spec, folder, finished, broke twice, skipped). A run folder holds
    a block under its place in the schedule (block_<place>_<setup>); its name is None when its kind is not read. A
    publishable copy holds it under its name, which its schedule writes ("block") and which must be its kind and its
    rank (block_names)."""
    names = block_names(settings["schedule"])
    out = []
    for b, spec in enumerate(settings["schedule"]):
        if copy:
            key = spec.get("block")
            copy_name(state["run_id"], key, names.get(b), spec["kind"])
            folder, done = block_folder(key, spec["setup"]), key in state["blocks_done"]
        else:
            key, folder, done = str(b), "block_%02d_%s" % (b, spec["setup"]), b in state["blocks_done"]
        out.append((names.get(b), spec, folder, done,
                    key in state.get("blocks_failed", {}) and key in state.get("blocks_retried", {}),
                    key in state.get("blocks_skipped", {})))
    return out


def step_budgets(block_folder):
    """The token budget per step that each server of a block names in its log (vLLM's scheduler line), one entry per
    log: the value, or None when the log names none or several."""
    out = []
    for f in sorted(os.listdir(block_folder)):
        if SERVER_LOG.match(f):
            with open(os.path.join(block_folder, f), errors="replace") as h:
                values = {int(x) for x in SCHEDULER.findall(h.read())}
            out.append(values.pop() if len(values) == 1 else None)
    return out


def block_runs(folder, name, summary, report, budgets, k, block, run_id):
    """The counted runs of one finished block, and the C1 outliers of those runs. name: the block's folder; block: its
    name ("margin 2"); budgets: the token budget per step of each of its servers (step_budgets, or a publishable
    copy's block_summary.json)."""
    checked = {lv["name"]: lv for lv in report.get("levels", [])}
    valid = []
    for lv in summary["steps"]["levels"]:
        if lv["kind"] != "long":
            continue
        if not (lv.get("errors") == 0 and lv.get("client_on_time") is True and lv.get("rc") == 0):
            continue
        res = _load_json(os.path.join(folder, name, lv["name"] + ".json"), "%s: %s/%s.json" % (run_id, name,
                                                                                               lv["name"]))
        try:
            res = client_times(res)
            counts = search.count_over(res, SLO)
        except (KeyError, ValueError, TypeError) as e:
            refuse("%s: %s/%s.json cannot be counted request by request: %s" % (run_id, name, lv["name"], e))
        ttfts, lats, outs = res["ttfts"], res["latencies"], res["output_lens"]
        tpots = [(lat - ft) / (n - 1) for lat, ft, n in zip(lats, ttfts, outs) if n > 1]
        slow = [n for lat, ft, n in zip(lats, ttfts, outs) if n > 1 and (lat - ft) / (n - 1) * 1000 > SLO["tpot"]]
        if len(slow) != counts["over_tpot"]:  # search.count_over's definition, request by request
            refuse("%s: %s/%s: the slow requests' output tokens do not match search.count_over" % (run_id, name,
                                                                                                    lv["name"]))
        holds = search.holds(counts, SLO, "long")
        if "holds" in lv and lv["holds"] is not holds:  # the run folders keep the verdict the machine gave
            refuse("%s: %s/%s: its recorded verdict is not the one the holding rule gives here (search.py)"
                   % (run_id, name, lv["name"]))
        valid.append({"k": k, "block": block, "folder": name, "name": lv["name"], "role": lv.get("role"),
                      "traffic": lv.get("traffic"),
                      "m": lv["sec_multiplier"], "holds": holds,
                      "completed": counts["completed"], "over_tpot": counts["over_tpot"],
                      "over_ttft": counts["over_ttft"], "rate": lv["num_prompts"] / lv["seconds"],
                      "out_tps": res["total_output_tokens"] / res["duration"],
                      "in_tps": res["total_input_tokens"] / res["duration"],
                      "mean_tpot_ms": 1000 * statistics.mean(tpots) if tpots else None,
                      "mean_ttft_ms": 1000 * statistics.mean(ttfts) if ttfts else None,
                      "p99_ttft_ms": 1000 * percentile(ttfts, 99) if ttfts else None,
                      "p99_tpot_ms": 1000 * percentile(tpots, 99) if tpots else None,
                      "in_flight": in_flight_max(res["start_times"], lats)
                      if len(res.get("start_times") or []) == len(lats) else None,
                      "slow_outs": slow, "budgets": budgets})
    runs = []
    for role in dict.fromkeys(p["role"] for p in valid):
        mine = [p for p in valid if p["role"] == role]
        if role == "search":  # the last valid attempt of each speed
            last = {}
            for p in mine:
                last.pop(p["m"], None)
                last[p["m"]] = p
            mine = list(last.values())
        runs += mine
    outliers = 0
    for p in runs:  # every counted level is C1 and C2 in check_report.json
        c = checked.get(p["name"])
        if not c or c.get("C1") is not True or c.get("C2") is not True:
            refuse("%s: %s/%s is counted but not C1 and C2 in check_report.json: nothing of this machine is read"
                   % (run_id, name, p["name"]))
        p["outliers"] = c.get("other_ttft_outliers") or 0
        outliers += p["outliers"]
    return runs, outliers


def copy_number(state, k):
    """A publishable copy holds its machine's number (public_copy.py numbers the containers in the order given):
    given as another machine, it is refused."""
    if state.get("machine") != k:
        refuse("%s: its publishable copy is machine %s's, given as machine %d" % (state["run_id"], state.get("machine"),
                                                                                    k))


def one_kind_of_folder(machines):
    """All run folders, or all publishable copies: never both (their checks differ)."""
    if len({mc["copy"] for mc in machines}) != 1:
        refuse("the folders must be all run folders or all publishable copies: %s" % ", ".join(
            "%s %s" % (mc["run_id"], "copy" if mc["copy"] else "run folder") for mc in machines))


def load_machine(folder, k, prices):
    """One container's runs and what the checks compare. The folder is a run folder, or its publishable copy
    (public_copy.py: run_summary.json, and a block_summary.json per block, in place of the run's files). On a copy,
    what public_copy.py checked on the run folder (the container ended, was not started again, had no block cut, came
    in the order of the starts) is not checked again; the copy holds its number (machine k) and its price per second.
    Only the blocks of kind search, margin and exit are read; a block of another kind must have finished, or been
    skipped, or it gives P1b if it broke twice."""
    state, settings, copy = read_run(folder)
    run_id = state["run_id"]
    kind = container_kind(settings)
    if copy:
        copy_number(state, k)
        start, price, code = None, state["price_per_s"], {}
    else:
        if "end" not in state:
            refuse("%s: its container did not end (interrupted machine)" % run_id)
        if len(state["containers"]) != 1:
            refuse("%s: started again by Modal" % run_id)
        start, code = state["containers"][0]["start"], state["containers"][0]["code_md5"]
        price = round(prices[run_id]["usd"] / _seconds(start, state["end"]), PRICE_DECIMALS)
    if state.get("blocks_cut"):  # by the container's time, or for lack of text sets
        refuse("%s: blocks cut (%s): nothing is read"
               % (run_id, "; ".join("block %s: %s" % x for x in sorted(state["blocks_cut"].items()))))
    if settings["slo_ms"] != SLO:
        refuse("%s: the SLO of its settings is not 450 ms and 40 ms" % run_id)
    setups = list(dict.fromkeys(b["setup"] for b in settings["schedule"]))
    if setups != [SETUP]:
        refuse("%s: one setup only, %s, not %s" % (run_id, SETUP, ", ".join(setups)))
    t = settings["texts"]
    mc = {"k": k, "run_id": run_id, "kind": kind, "start": start, "copy": copy, "price_per_s": price,
          "broke_twice": False, "passes": [], "vllm": set(), "outliers": None if copy else 0,
          "loads": settings.get("margin_loads") or state.get("margin_loads"),
          "code_md5": {n: code.get(n) for n in CODE},
          "router_version": state.get("router_version"), "trace_md5": settings["trace_md5"],
          "texts": [t["meta"]["md5"]] + [e["md5"] for e in t["sets"]],
          "settings": {key: v for key, v in settings.items() if key not in WRITTEN}}
    for block, spec, name, done, broke, skipped in listed(state, settings, copy):
        if done:
            if block is None:  # a block of another kind: not read
                continue
            if copy:  # the copy's block_summary.json: the levels, their checks, the servers' budgets, vLLM
                bs = _load_json(os.path.join(folder, name, COPY_BLOCK), "%s: %s/%s" % (run_id, name, COPY_BLOCK))
                summary = {"steps": {"levels": bs["levels"]}}
                report = {"levels": [{key: lv[key] for key in ("name", "C1", "C2") if key in lv}
                                     for lv in bs["levels"]]}
                budgets = bs["step_budgets"]
                mc["vllm"].update(bs["vllm"])
            else:
                summary = _load_json(os.path.join(folder, name, "summary.json"), "%s: %s/summary.json" % (run_id,
                                                                                                           name))
                report = _load_json(os.path.join(folder, name, "check_report.json"),
                                    "%s: %s/check_report.json (check_bench.py on every finished block)"
                                    % (run_id, name))
                for rep in summary.get("vllm_reported", []):
                    for note in rep.get("notes", []):
                        mc["vllm"].update(VLLM.findall(note))
                budgets = step_budgets(os.path.join(folder, name))
            runs, outliers = block_runs(folder, name, summary, report, budgets, k, block, run_id)
            mc["passes"] += runs
            if not copy:  # C1's other outliers: a note on the run folders, never published
                mc["outliers"] += outliers
        elif broke:
            mc["broke_twice"] = True
        elif not skipped:  # a container with a cut block is refused above
            refuse("%s: %s is neither finished, nor broken twice, nor skipped" % (run_id, name))
    return mc


def load_machines(folders, prices):
    machines = [load_machine(folder, k, prices) for k, folder in enumerate(folders, start=1)]
    one_kind_of_folder(machines)
    starts = [mc["start"] for mc in machines]
    if not machines[0]["copy"] and starts != sorted(starts):  # on copies: their numbers, checked by load_machine
        refuse("the containers must be given in the order of their start: %s" % ", ".join(starts))
    kinds = [mc["kind"] for mc in machines]
    if kinds[0] != "machine1" or kinds.count("machine1") > 1 or kinds[1:2] not in ([], ["machine2"]) \
            or kinds.count("machine2") > 1 or kinds.count("door") > 1 \
            or [KIND_ORDER[x] for x in kinds] != sorted(KIND_ORDER[x] for x in kinds):
        refuse("the containers must be machine 1, then machine 2, then the door's: %s" % ", ".join(kinds))
    for mc in machines[1:]:
        for key in ("code_md5", "vllm", "router_version", "trace_md5", "texts"):
            if mc[key] != machines[0][key]:
                refuse("%s and %s: different %s" % (machines[0]["run_id"], mc["run_id"], key))
        if mc["settings"] != machines[0]["settings"]:  # every setting but each container's own
            refuse("%s and %s: different settings: %s" % (machines[0]["run_id"], mc["run_id"], ", ".join(sorted(
                x for x in set(mc["settings"]) | set(machines[0]["settings"])
                if mc["settings"].get(x) != machines[0]["settings"].get(x)))))
        if mc["loads"] and mc["loads"] != machines[0]["loads"]:
            refuse("%s: its margin loads %s are not machine 1's, %s" % (mc["run_id"], mc["loads"],
                                                                         machines[0]["loads"]))
    if len(machines[0]["vllm"]) != 1:
        refuse("%s: not one vLLM version in its blocks: %s" % (machines[0]["run_id"], sorted(machines[0]["vllm"])))
    return machines


def gap_levels(machines):
    return [p for mc in machines for p in mc["passes"] if p["role"] == "gap"]


def report(machines, quality, verdict_md5, verdict_file="verdict.json"):
    """The published output (tables, sentences, provenance) and the notes (stderr). verdict_file: the name
    of the step 1 verdict given, which the quality line names with its md5."""
    notes = []
    m, reason = published(machines)
    if m is not None:
        bad = [(p["k"], p["name"], round(p["out_tps"] / GPUS)) for p in counted(machines)
               if p["m"] == m and not BAND[0] <= p["out_tps"] / GPUS <= BAND[1]]
        if bad:
            refuse("outside the band of %d to %d output tokens per second and per GPU at the published load: %s; "
                   "re-read the bench before any reading" % (BAND[0], BAND[1], bad))
    out = ["| load (m) | requests/s | runs held | runs | over 40 ms per output token | over 450 ms to the first "
           "token | machines |", "|---|---|---|---|---|---|---|"]
    for x in sorted({p["m"] for p in margin_runs(machines)}):  # the margin's loads only
        runs = runs_at(machines, x)
        out.append("| %g | %.1f | %d | %d | %s | %s | %s |" % (
            x, down(runs[0]["rate"]), sum(1 for p in runs if p["holds"]), len(runs),
            span(min(p["over_tpot"] for p in runs), max(p["over_tpot"] for p in runs)),
            span(min(p["over_ttft"] for p in runs), max(p["over_ttft"] for p in runs)),
            ", ".join(str(k) for k in sorted({p["k"] for p in runs}))))
    out += ["", RUNS_HEAD, "|---|---|---|---|---|---|---|"]  # every run of the margin, per limit
    for p in sorted(margin_runs(machines), key=lambda p: (p["k"], block_key(p["block"]), p["m"])):
        out.append("| %d | %s | %g | %.1f | %s | %s | %s |" % (p["k"], block_cell(p["block"]), p["m"], down(p["rate"]),
                                                             "yes" if p["holds"] else "no",
                                                             "{:,}".format(p["over_tpot"]),
                                                             "{:,}".format(p["over_ttft"])))
    rule, rule_note = rule_sentence(machines, m)  # under the table of runs
    if rule:
        out += ["", "- " + rule]
    if rule_note:
        notes.append(rule_note)
    out += ["", FIGURE_HEAD, "|---|---|---|---|---|"]
    lines, m = sentences(machines)
    if m is None:
        out.append("| %s | - | - | - | %s |" % (SETUP, quality))
    else:
        c, c_all = costs(machines, m)
        rate = down([p for p in counted(machines) if p["m"] == m][0]["rate"])
        out.append("| %s | %.1f | %.2f | %.2f | %s |" % (SETUP, rate, c_all, c, quality))
    out.append("")
    out += ["- " + line for line in lines]
    levels = gap_levels(machines)
    if levels:
        sentence, _ = gap_sentence(levels)
        if sentence and same_slow(levels):
            out.append("- " + sentence)
        elif sentence:
            notes.append("no gap sentence: the slow requests of the random-token runs and of the text "
                         "runs do not overlap")
        out += ["", "| gap run | prompts | over 40 ms per output token | over 450 ms to the first token | mean time "
                    "per output token (ms) | mean time to first token (ms) | output tokens/s |",
                "|---|---|---|---|---|---|---|"]
        for i, p in enumerate(levels, start=1):
            out.append(("| %d | %s | %s | %s | " + GAP_MS + " | %s | %s |") % (
                i, "WildChat" if p["traffic"] == "texts" else "random tokens", "{:,}".format(p["over_tpot"]),
                "{:,}".format(p["over_ttft"]), p["mean_tpot_ms"], "{:,.1f}".format(p["mean_ttft_ms"]),
                "{:,.1f}".format(p["out_tps"])))
        if not throughput_control(levels):
            notes.append("the gap's output throughput differs by more than 0.2 %% between two levels of the same kind: "
                         "re-read the bench: %s" % [(p["traffic"], round(p["out_tps"], 1)) for p in levels])
    out.append("")
    if m is not None:
        f = margin_fields(machines, m)
        slow, table = slow_lines(machines)  # the slow requests, next to the figure
        out += ["- " + line for line in slow] + [""] + table + [""]
        if f["rate_h"] is None:
            notes.append("no margin sentence: no run of the margin one step heavier ({n} and {n_h} count the margin's "
                         "runs only)")
        elif f["k"] < 2:
            notes.append("no margin sentence: the runs at the published load are on one machine only (half of them on "
                         "each machine are needed)")
        if len(f["allowed_all"]) > 1:
            notes.append("the early-stopping rule's threshold differs between the runs at the published load: %s"
                         % f["allowed_all"])
    out.append("Machines: %s." % ", ".join(MACHINE.format(  # each machine's run and its price per second
        k=mc["k"], run_id=mc["run_id"], price="%.*f" % (PRICE_DECIMALS, mc["price_per_s"])) for mc in machines))
    first = machines[0]
    out.append(PROVENANCE.format(vllm=sorted(first["vllm"])[0], router=first["router_version"],
                                 trace=first["trace_md5"][:8], texts=first["texts"][0][:8]))
    out.append(QUALITY.format(file=verdict_file, md5=verdict_md5[:8]))
    for mc in machines:
        if mc["outliers"] is not None:  # counted on the run folders only
            notes.append("container %d %s: %d requests C1 reports as other outliers in its counted runs"
                         % (mc["k"], mc["run_id"], mc["outliers"]))
    if m is None:
        notes.append("nothing published: %s" % (reason or "no P1b either, no reason applies (a run failed lighter "
                                                          "than the margin's lightest load, which held in all its "
                                                          "runs)"))
    return out, notes


def main():
    if len(sys.argv) < 4:
        refuse("usage: summarize_cost.py <prices.json> <step 1 verdict.json> <container folder> [...]")
    with open(sys.argv[1]) as f:
        prices = json.load(f)
    with open(sys.argv[2], "rb") as f:
        raw = f.read()
    quality = quality_from(json.loads(raw))
    out, notes = report(load_machines(sys.argv[3:], prices), quality, hashlib.md5(raw).hexdigest(),
                        os.path.basename(sys.argv[2]))
    print("\n".join(out))
    for note in notes:
        print("note (not published): " + note, file=sys.stderr)


if __name__ == "__main__":
    main()
