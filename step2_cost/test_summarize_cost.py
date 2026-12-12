"""step2_cost: test summarize_cost.py on invented containers. The case table, then the checks. m is the trace's
speed multiplier (smaller is heavier); L 4, H 3.36, Lp 4.76, Lpp 5.66; "margin" a margin run, "search" a search run.
The published counts, tables and margin sentence read the margin's runs only (margin and exit blocks of machines 1
and 2, and of the door's container); the rule of the published load also reads machine 1's search and the gap's text
runs.

| case | what is measured | what must be written |
|---|---|---|
| a. L published | search: L held, H failed; 5 margin runs per machine at L and Lp held; the gap's two text runs at L held | L; {n} 10 (the margin's runs only), {k} two; no run of the margin one step heavier: no margin sentence |
| b. Lp published | as a, but one margin run at L failed on machine 2 | Lp; {n} 10; one step heavier, L, "in 9 of 10" (the margin's runs only) |
| c. Lpp published | as a, but one margin run at Lp failed; 5 exit runs per machine at Lpp held | Lpp; {n} 10; heavier Lp, "in 9 of 10" |
| c with the door's container (3 containers) | machine 2 alone saw Lp fail: its 5 exit runs and the door's container's 5 | Lpp; {k} two (machine 2 and the door's container) |
| L held everywhere, Lp failed once | | L not published; the door; Lpp |
| Lpp failed too | | P1b "it failed in at least one run at the lightest load of its margin" |
| a search run at Lp | the search played a long level at Lp (held); L failed once on machine 2: Lp published | {n} 10: the search's run counts for the published load, not in {n} |
| the published load among the margin's loads only | machine 1's search held a long level at 6.74 (not a margin load); L, Lp and Lpp each failed once in the margin; a search long level held at 6.73, lighter than L 5.66 (Lp 6.74), and L failed once | P1b, the margin's reason; Lp published, not 6.73, one step heavier L "in 9 of 10" |
| one machine at the published load | machine 2 alone saw Lp fail, the door's container did not run | Lpp; no margin sentence, a note |
| broke twice; no limit | a block broke twice on machine 2; machine 1 without margin loads | P1b with its reason |
| no run failed | every counted run held, machine 1 with margin loads (impossible: its search's H failed) | refused: the folders contradict each other |
| the gap: six orderings | the four mean times per token in each of the 6 orderings of 2 random and 2 text levels | "lower" or "higher" only when both random levels are on one side (2 of 6) |
| the gap: a tie at 0.01 ms | random tokens 30.001 and 30.002 ms, texts 30.004 and 30.0049 ms (all written 30.00) | no consistent order: the sentence is judged on the times as the gap table writes them |
| the gap: throughput | two levels of one kind 0.3 % apart; the kinds 0.3 % apart, each kind within 0.1 % | a note: re-read the bench; no note |
| the gap: a random level failed at L | | the published load unchanged (random tokens are another traffic) |
| the gap: a text level failed at L | | L failed once: not published (the gap's text runs count for the published load, not in {n}) |
| rounding | rates down to 0.1, costs up to the cent | as written |
| the band (100 to 2,000) | a run at the published load at 99 output tokens per second and per GPU; at 100 | refused; written |
| folders, end to end | two machines' folders (machine 1: search, margin, and a block of kind fixed after its exit blocks; machine 2: margin, gap; a late search level run again; a failed attempt set aside) | the exact published lines (no margin sentence: no run of the margin at H), the table rows (the margin's runs only), the gap table, the lines on the slow requests; the block of kind fixed not read, but a block of kind fixed broken twice still gives P1b (read in state.json); the same output on the white list's copy (public_copy.py), byte for byte, and the same notes but C1's outliers, a note of the run folders |
| the names of the blocks | a schedule of search, margin, margin, exit, exit and fixed blocks; one of margin, margin and exit blocks | "search 1", "margin 1", "margin 2", "exit 1", "exit 2", no name for the fixed block; "margin 1", "margin 2", "exit 1"; the table of runs writes a margin block's rank and an exit block's name |
| the client's times | a result's start_times, ttfts, latencies and duration, as the client wrote them; the same requests from another value of the client's clock | start_times counted from the level's first request, every time rounded to the nanosecond; the same values; the same again when read twice |
| the white list's copy | the copy of the folders' two machines; it given as another machine; one of its blocks under another name; a run folder and a copy together; a folder holding both state.json and run_summary.json | its schedule and its folders name the blocks by kind and rank, the same runs and price per second as on the run folder; refused; refused; refused; refused |
| the sentence under the table of runs, the Machines line, the figure's columns | one failed run at L (p99 30.01 ms); two at L; the failed run's p99 at 45 ms; a run allowed fewer requests over a limit; no run | the sentence under the table of runs, its run, its load and its 40 requests over 40 ms; "the two runs ... 30 and 40"; the rule only and a note; no sentence and a note; no sentence; the sentence right under the table of runs; the figure's columns all tokens first; the Machines line: each machine's run and its price per second, said rounded; the line after it: vLLM, the router, the trace and the text sets |
| the slow requests | the folders' margin runs (8 runs at L and Lp: 36 slow requests of 120 output tokens, 6 over 450 ms to the first token); a run's slow requests at 3 output tokens, another's at 7; none slow; 1 request over 450 ms; a server log without the step budget; two servers with two budgets; requests ending and starting at one instant | "had 120 output tokens (0 of 36 had 5 or fewer), and 6 requests took over 450 ms to the first token", the step budget 16,384, the table per load (p99 up to 0.1 ms, tokens per second down, the most in flight at one instant); "3 to 7"; "no request was over 40 ms per output token"; "1 request took"; refused twice; the end before the start |
| the texts | the published lines | P1 under "the early-stopping rule", the cost of all tokens first; the gap sentence with "Every other figure of this project uses real text"; the table of runs with requests/s, without the role |
| the quality line | the verdict given under another name; a verdict holding requests_sent_again, or phrases.status | the line names the file given and its md5; refused, the publishable version asked |
| a container of no known kind | a container whose blocks are all fixed | refused |
| refused | no end; started again; SLO; another setup; two setups; out of order; machine 2 first; code, vLLM, router, trace, text sets differ; a recorded verdict not the holding rule's (the rule's own accepted); summary.json, check_report.json or a result file missing; a counted level not C1; a block in no list; step 1's verdict not the measure's; two machine 1 (the dry run given too); the door's container without machine 2; a block cut by the container's time; a stop for lack of text sets; other settings; other margin loads | the program stops with its message |
| the last valid attempt | a search level late then run again; a search's levels in conflict run again; a margin level late then run again | the last valid attempt counts in a search; in a margin, every valid run |
| equal ends | a range of slow requests whose two ends are equal (1 in every run; 0 or 70 in a row of the table) | one number, in the margin sentence and in the table of loads |
| no reason applies | machine 1's search failed a long level at 5.6 (between Lp and Lpp; search.py never gives that with a limit); the margin held everywhere | no P1b, a note |
| the frozen texts | P1b's three reasons; the gap's two sentences; the quality cell | the texts copied in this test; the quality in step 1's order (MMLU-Pro, GPQA Diamond) |
| published lines | every line the program prints, the door's container among them | English typography ("19%", "$60.00"), no word of this project's own (door, gap level, container columns), no dash; the door's container numbered after machines 1 and 2 |
| the provenance lines | the folders' two machines, 3 h each | "$0.0055556 per second, rounded to 7 decimals" (the price of the container's time, rounded); then "vLLM 0.34.0; vllm-router 0.1.17; trace 99999999; text sets meta 11111111." |
| the thousands' comma in the tables | machine 2's failed margin run at L with 1,234 requests over 40 ms per output token, then also 5,678 over 450 ms to the first token; the gap's last random-token level with 3,456 and 2,345 slow requests and a mean time to first token of 1,234.56 ms; the gap's output tokens/s in the folders; a range of two different ends past 999 | "3 to 1,234" in the table of loads and "1,234" in the table of runs, then "5,678" in the table of runs; "3,456", "2,345" and "1,234.6" in the gap table, and "1,336.7" in that of the folders; "1,234 to 5,678" |
Planted defects (each must make its own check fail): a search run counted in the published counts; a gap run counted
in them; the published load blind to the
gap's text runs; the gap sentence on the first pair only; the lowest cost instead of the highest; the published load
outside the margin's loads; the gap's throughput control across the kinds; a range of equal ends written as two
numbers; the old fallback reason when no reason applies; the quality in alphabetical order; a space before the percent
sign; the gap sentence on the times as measured, not as written. The white list's copy: a block of another kind read
(machine 1's block of kind fixed); the blocks named by their place in the schedule; the names of a copy's blocks not
checked; the table of runs writing a margin block's whole name; the copy's machine number not checked; a run folder
and a copy taken together; the client's times not rounded to the nanosecond. The
slow requests: read over every run (the search's and the gap's); the p99 rounded down; the most in flight with a start
before an end at one instant; one server's step budget read, the other's ignored. The texts: the old P1 (MLPerf's
name, the output tokens' cost first); the gap sentence without its
end; the old table of runs (the role, no requests/s); a verdict with internal fields accepted; the quality line
naming verdict.json whatever the file; the sentence under the table of runs without its failed run, or without its
failed runs; the figure's columns in their old order; the Machines line without "rounded to 7 decimals"; the line
after it without the trace; the slow requests' sentence on "the 20 published runs".
Usage: python3 -I -B test_summarize_cost.py <empty work dir>     (exit code 0 if every case behaves as expected)
"""
import bisect
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import summarize_cost as sc  # noqa: E402

PRICE = 16.09 / 3600
LOADS = {"L": 4.0, "H": 3.36, "Lp": 4.76, "Lpp": 5.66}
SETUP = "nvidia-nvfp4-2x1"
CHECKS = []
# the frozen texts, copied here so that a change of the templates is seen
P1 = ("nvidia-nvfp4-2x1 sustains {rate} requests/s within the SLO under the early-stopping rule (p99 TTFT <= 450 ms, "
      "p99 TPOT <= 40 ms), at ${cost_all} per million tokens, input and output (${cost} per million output tokens).")
MARGIN = ("At {rate} requests/s, nvidia-nvfp4-2x1 held the SLO in all {n} runs on {k} machines (requests over 40 ms per "
          "output token: {tpot}; over 450 ms to the first token: {ttft}; {allowed} allowed for each); one "
          "step heavier, at {rate_h} requests/s, in {k_h} of {n_h}.")
# more frozen texts, copied here so that a change of the templates is seen
REASONS = {"broke": "a block broke twice on machine 2", "search": "the search found none",
           "margin": "it failed in at least one run at the lightest load of its margin"}
GAP = ("Real text or random tokens: on one server start, two runs of each gave about the same number of slow "
       "requests, and a mean time per output token within {pct}% (real text slightly {speed}). Every other figure of "
       "this project uses real text.")
GAP_NONE = ("Real text or random tokens: on one server start, two runs of each gave about the same number of slow "
            "requests, and a mean time per output token within {pct}%, in no consistent order. Every other figure of "
            "this project uses real text.")
QUALITY = "MMLU-Pro reproduced; GPQA Diamond reproduced; IFBench no verdict"
# more frozen texts, copied here
SLOW = ("In the {runs} runs listed above, every request over 40 ms per output token had {tokens} output tokens "
        "({short} of {slow} had 5 or fewer), and {ttft}.")
# the Machines line and the line after it (as full_of's machines give it), the figure's table (all tokens first, as
# P1) and the sentence under the table of runs
MACHINE = "machine {k} {run_id} (${price} per second, rounded to 7 decimals)"
PROVENANCE = "vLLM 0.34.0; vllm-router 0.1.17; trace 99999999; text sets meta 11111111."
FIGURE_HEAD = ("| setup | max_rate_within_slo_rps | cost_per_m_tokens_usd | cost_per_m_output_tokens_usd | quality "
               "(step 1) |")
RULE = ("With {n} requests per run{others}, the early-stopping rule allows {allowed} requests over each limit "
        "({share}%), about the {pct}th percentile rather than the 99th{failed}.")
RULE_FAILED = (": the {count} runs that failed at {rate} requests/s had their p99 time per output token under 40 ms, "
               "but {overs} requests over it")
STEP = ("The server keeps vLLM's default token budget per step on B200 (max_num_batched_tokens, 16,384 tokens); smaller "
        "budgets are measured in step 4.")
SLOW_HEAD = ("| requests/s | runs | p99 time to first token, per run (ms) | p99 time per output token, per run (ms) | "
             "input tokens/s (two GPUs) | output tokens/s (two GPUs) | requests in flight at once (two GPUs), at most |")
RUNS_HEAD = ("| machine | block | load (m) | requests/s | held | over 40 ms per output token | over 450 ms to the first "
             "token |")
SCHEDULER = "INFO [scheduler.py:354] Chunked prefill is enabled with max_num_batched_tokens=%d."


def check(name, ok, *details):
    CHECKS.append((name, bool(ok), details))


def rate_of(m):
    return 4000 / (87.76 * m + 20.7) * 1.0  # requests per second of a long level at m (about, for the tests)


def run(k, role, m, holds, traffic="texts", tpot=3, ttft=1, mean_tpot=30.0, out_tps=1400.0, block=1):
    """A run on plain data. block: the rank of its block among those of its kind (the gap's runs are in a margin
    block), which makes its block's name ("margin 3")."""
    r = rate_of(m)
    over = tpot if holds else 40
    name = "%s %d" % ("margin" if role == "gap" else role, block)
    return {"k": k, "block": name, "name": "%s_%g" % (role, m), "role": role, "traffic": traffic, "m": m,
            "holds": holds, "completed": 4005, "over_tpot": over, "over_ttft": ttft, "rate": r,
            "out_tps": out_tps, "in_tps": out_tps * 15, "mean_tpot_ms": mean_tpot, "mean_ttft_ms": 250.0,
            "p99_ttft_ms": 190.04, "p99_tpot_ms": 30.01, "in_flight": 17, "slow_outs": [3] * over,
            "budgets": [16384, 16384]}


def machine(k, kind, passes, loads=None, broke=False, price=PRICE):
    return {"k": k, "run_id": "r%d" % k, "kind": kind, "price_per_s": price, "broke_twice": broke, "passes": passes,
            "loads": loads}


def m1(lp=True, l_fail=False, lp_fail=False, exits=False, lpp_fail=False, search_lp=False):
    p = [run(1, "search", 4.0, True), run(1, "search", 3.36, False)]
    if search_lp:
        p.append(run(1, "search", 4.76, True))
    for b in range(5):
        p.append(run(1, "margin", 4.0, True, tpot=3 + b, block=b + 1))
        p.append(run(1, "margin", 4.76, not (lp_fail and b == 2), tpot=2, block=b + 1))
    if exits:
        p += [run(1, "exit", 5.66, not (lpp_fail and b == 0), tpot=1, block=b + 1) for b in range(5)]
    return machine(1, "machine1", p, LOADS)


def gap_tps(*levels):
    """The gap's levels in their order, (traffic, output tokens per second) each, for the throughput control."""
    return [{"traffic": t, "out_tps": v} for t, v in levels]


KINDS_APART = gap_tps(("random", 1404.2), ("texts", 1400.0), ("texts", 1401.4), ("random", 1405.0))
TIE = [{"traffic": "random", "mean_tpot_ms": 30.001}, {"traffic": "texts", "mean_tpot_ms": 30.004},
       {"traffic": "texts", "mean_tpot_ms": 30.0049}, {"traffic": "random", "mean_tpot_ms": 30.002}]  # all 30.00


def search_held_off_margin():
    """The published load among the margin's loads only: L failed once (machine 2), Lp once and Lpp once (machine 1's
    margin and exit runs), while machine 1's search held a long level at 6.74, not a margin load."""
    ms = [m1(lp_fail=True, exits=True, lpp_fail=True), m2(l_fail=True, exits=True)]
    ms[0]["passes"].append(run(1, "search", 6.74, True))
    return ms


def m2(l_fail=False, exits=False, gap=None):
    p = []
    for b in range(5):
        p.append(run(2, "margin", 4.0, not (l_fail and b == 3), tpot=4, block=b + 1))
        p.append(run(2, "margin", 4.76, True, tpot=2, block=b + 1))
    gap = gap if gap is not None else [("random", True, 30.0), ("texts", True, 31.0), ("texts", True, 31.5),
                                       ("random", True, 30.2)]
    p += [run(2, "gap", 4.0, h, traffic=t, mean_tpot=mt, tpot=6, block=5) for t, h, mt in gap]
    if exits:
        p += [run(2, "exit", 5.66, True, tpot=1, block=b + 1) for b in range(5)]
    return machine(2, "machine2", p, LOADS)


def lighter_search_fail():
    """machine 1's search failed a long level at 5.6 (lighter than Lp 4.76, heavier than Lpp 5.66; search.py never
    gives margin loads then, but the core reads the runs it is given); the margin held everywhere, the door stayed
    closed. Nothing is published, and no P1b reason applies."""
    p1 = [run(1, "search", 5.6, False), run(1, "search", 4.0, True), run(1, "search", 3.36, False)]
    p2 = []
    for b in range(5):
        p1 += [run(1, "margin", 4.0, True, block=b + 1), run(1, "margin", 4.76, True, block=b + 1)]
        p2 += [run(2, "margin", 4.0, True, block=b + 1), run(2, "margin", 4.76, True, block=b + 1)]
    return [machine(1, "machine1", p1, LOADS), machine(2, "machine2", p2, LOADS)]


def door_case():
    """Machine 2 alone saw Lp fail; its 5 exit runs and the door's container's 5 at Lpp."""
    door = machine(3, "door", [run(3, "exit", 5.66, True, block=b + 1) for b in range(5)], LOADS)
    ms = [m1(), m2(exits=True), door]
    ms[1]["passes"][1]["holds"] = False  # machine 2 alone: its first margin run at Lp failed
    return ms


def full_of(ms):
    """The machines with what report() reads besides the runs."""
    return [dict(x, code_md5=CODE_MD5, vllm={"0.34.0"}, router_version="0.1.17",
                 trace_md5="9" * 32, texts=["1" * 32], outliers=0) for x in ms]


def report_of(ms):
    try:
        return sc.report(full_of(ms), "q", "0" * 32)
    except Exception as e:  # noqa: BLE001  (a crash fails the check)
        return ["crash: %r" % e], []


def not_english(lines):
    """what the published lines must not hold: a space before the percent sign or a dollar sign after the
    number (French typography), a word of this project's working vocabulary (the patterns below), a dash (em or
    en)."""
    text = "\n".join(lines)
    return [b for b in (r"\d %", r"\d \$", r"\bplan\b", r"\bdoor", "—", "–", r"\| containers? \|",
                        r"gap level", r"crash: ") if re.search(b, text)]


def core_cases():
    ms = [m1(), m2()]
    lines, m = sc.sentences(ms)
    rate = math.floor(round(rate_of(4.0) / 0.1, 6)) / 10
    cost = math.ceil(round(PRICE * 1e6 / 1400.0 / 0.01, 6)) / 100
    cost_all = math.ceil(round(PRICE * 1e6 / (1400.0 * 16) / 0.01, 6)) / 100
    want = [P1.format(rate="%.1f" % rate, cost="%.2f" % cost, cost_all="%.2f" % cost_all)]
    f = sc.margin_fields(ms, 4.0)
    check("a. L published: P1 alone ({n} 10, the margin's runs only; two machines; no run of the margin one "
          "step heavier, so no margin sentence)", m == 4.0 and lines == want
          and (f["n"], f["k"], f["n_h"]) == (10, 2, 0), lines, want, f)
    check("equal ends written as one number, others as a range", (sc.span(0, 0), sc.span(1, 1), sc.span(3, 9))
          == ("0", "1", "3 to 9"), sc.span(0, 0), sc.span(3, 9))
    ms = [m1(), m2(l_fail=True)]
    m, _ = sc.published(ms)
    f = sc.margin_fields(ms, m) if m else {}
    check("b. L failed once: Lp published; heavier L in 9 of 10 (the margin's runs only)", m == 4.76
          and f["n"] == 10 and f["m_h"] == 4.0 and (f["k_h"], f["n_h"]) == (9, 10), m, f)
    ms = [m1(lp_fail=True, exits=True), m2(exits=True)]
    m, _ = sc.published(ms)
    f = sc.margin_fields(ms, m) if m else {}
    check("c. Lp failed once: Lpp published; heavier Lp in 9 of 10", m == 5.66 and f["n"] == 10 and f["k"] == 2
          and (f["k_h"], f["n_h"]) == (9, 10), m, f)
    door = machine(3, "door", [run(3, "exit", 5.66, True, block=b + 1) for b in range(5)], LOADS)
    ms = [m1(), m2(exits=True), door]
    ms[1]["passes"][1]["holds"] = False  # machine 2 alone: its first margin run at Lp failed
    m, _ = sc.published(ms)
    f = sc.margin_fields(ms, m) if m else {}
    check("c with the door's container (3 containers): Lpp; {k} two", m == 5.66 and f["k"] == 2 and f["n"] == 10, m, f)
    out, _ = report_of(door_case())
    check("the published lines with the door's container: English typography, no word of this project's own; the "
          "door's container numbered after machines 1 and 2, each with its price per second; its exit runs under "
          "their block's name", not not_english(out)
          and "Machines: %s." % ", ".join(MACHINE.format(k=k, run_id="r%d" % k, price="0.0044694")
                                          for k in (1, 2, 3)) in out
          and "| 3 | exit 1 | 5.66 | %.1f | yes | 3 | 1 |" % sc.down(rate_of(5.66)) in out,
          not_english(out), [x for x in out if x.startswith(("Machines", "| 3 |"))])
    ms = [m1(lp_fail=True, exits=True), m2(exits=True)]
    check("L held everywhere, Lp failed once: L not published, Lpp", sc.published(ms)[0] == 5.66)
    ms = [m1(lp_fail=True, exits=True, lpp_fail=True), m2(exits=True)]
    check("Lpp failed too: P1b, the margin's reason", sc.sentences(ms)[0] == [sc.P1B.format(
        setup=SETUP, reason="it failed in at least one run at the lightest load of its margin")], sc.sentences(ms)[0])
    big = [m1(), m2(l_fail=True)]
    slow = next(p for p in big[1]["passes"] if p["role"] == "margin" and p["m"] == 4.0 and not p["holds"])
    slow["over_tpot"] = 1234  # machine 2's failed margin run at L, with 1,234 slow requests
    r4 = "%.1f" % sc.down(rate_of(4.0))
    rows = [x for x in report_of(big)[0] if x.startswith(("| 4 | %s |" % r4, "| 2 | 4 | 4 | %s |" % r4))]
    check("the thousands' comma in the tables: 3 to 1,234 in the table of loads, 1,234 in the table of runs",
          len(rows) == 2 and "| 3 to 1,234 |" in rows[0] and "| 1,234 |" in rows[1], rows)
    slow["over_ttft"] = 5678  # the same run: 5,678 over 450 ms to the first token
    big[1]["passes"][-1].update(over_tpot=3456, over_ttft=2345, mean_ttft_ms=1234.56)  # the gap's last random level
    rows = [x for x in report_of(big)[0] if x.startswith(("| 2 | 4 | 4 | %s |" % r4, "| 4 | random tokens |"))]
    check("the thousands' comma in the tables: over 450 ms in the table of runs; slow requests and mean time to first "
          "token in the gap table", rows == ["| 2 | 4 | 4 | %s | no | 1,234 | 5,678 |" % r4,
                                            "| 4 | random tokens | 3,456 | 2,345 | 30.20 | 1,234.6 | 1,400.0 |"], rows)
    check("the thousands' comma in a range of two different ends", sc.span(1234, 5678) == "1,234 to 5,678",
          sc.span(1234, 5678))
    ms = [m1(search_lp=True), m2(l_fail=True)]
    m, _ = sc.published(ms)
    check("a search run at Lp: counted for the published load, not in {n}: 10", m == 4.76
          and sc.margin_fields(ms, m)["n"] == 10
          and any(p["role"] == "search" and p["m"] == 4.76 for p in sc.counted(ms)), m)
    ms = [m1(), m2()]
    ms[1]["broke_twice"] = True
    check("broke twice: P1b", sc.published(ms) == (None, REASONS["broke"]), sc.published(ms))
    ms = [m1(), m2()]
    ms[0]["loads"] = None
    check("no limit: P1b", sc.published(ms) == (None, REASONS["search"]), sc.published(ms))
    ms = [m1(), m2()]
    for mc in ms:
        for p in mc["passes"]:
            p["holds"] = True
    msg = refused(sc.published, ms)
    check("no counted run failed, machine 1 with margin loads: refused (the folders contradict each other)",
          msg is not None and "contradict each other" in msg, msg)
    check("P1b's three reasons are the frozen ones", (sc.BROKE.format(k=2), sc.NO_LIMIT, sc.MARGIN_FAIL) == (
        REASONS["broke"], REASONS["search"], REASONS["margin"]))
    ms = lighter_search_fail()
    out, notes = report_of(ms)
    check("machine 1's search failed a load lighter than the margin's lightest, which held everywhere: no P1b, a "
          "note", sc.published(ms) == (None, None) and sc.sentences(ms)[0] == []
          and not any(x.startswith("- ") and not x.startswith("- With ") for x in out) and not not_english(out)
          and any("no reason applies" in x for x in notes), sc.published(ms), notes, out[-4:])
    check("the quality cell in step 1's order", sc.quality_from(VERDICT) == QUALITY
          and sc.quality_from(dict(VERDICT, tests={"zz": {"verdict": "x"}, "gpqa": {"verdict": "reproduced"},
                                                   "mmlu_pro": {"verdict": "not reproduced"}}))
          == "MMLU-Pro not reproduced; GPQA Diamond reproduced; zz x; IFBench no verdict", sc.quality_from(VERDICT))
    orders = {}
    for pos in ((0, 1), (2, 3), (0, 2), (0, 3), (1, 2), (1, 3)):  # the ranks of the two random levels among four
        values = [30.0, 30.5, 31.0, 31.5]
        r = [values[i] for i in pos]
        t = [values[i] for i in range(4) if i not in pos]
        levels = [{"traffic": "random", "mean_tpot_ms": r[0]}, {"traffic": "texts", "mean_tpot_ms": t[0]},
                  {"traffic": "texts", "mean_tpot_ms": t[1]}, {"traffic": "random", "mean_tpot_ms": r[1]}]
        orders[pos] = sc.gap_sentence(levels)[1]
    check("the gap: lower or higher only when both random levels are on one side (2 of 6)", orders == {
        (0, 1): "lower", (2, 3): "higher", (0, 2): None, (0, 3): None, (1, 2): None, (1, 3): None}, orders)
    check("the gap: the sentence's texts", sc.gap_sentence([{"traffic": "random", "mean_tpot_ms": 1.0}] * 2 + [
        {"traffic": "texts", "mean_tpot_ms": 2.0}] * 2)[0] == GAP.format(pct=100, speed="slower") and sc.gap_sentence(
        [{"traffic": "random", "mean_tpot_ms": 1.0}, {"traffic": "texts", "mean_tpot_ms": 2.0},
         {"traffic": "texts", "mean_tpot_ms": 0.5}, {"traffic": "random", "mean_tpot_ms": 0.9}])[0]
        == GAP_NONE.format(pct=300))
    slow4 = [dict(traffic=k, over_tpot=a, over_ttft=b) for k, a, b in (("random", 17, 0), ("texts", 17, 0),
                                                                     ("texts", 13, 0), ("random", 12, 0))]
    apart = [dict(x, over_tpot=x["over_tpot"] + (10 if x["traffic"] == "texts" else 0)) for x in slow4]
    check("the gap: \"about the same number of slow requests\" only when the two kinds' counts overlap",
          sc.same_slow(slow4) is True and sc.same_slow(apart) is False
          and sc.same_slow([dict(x, over_ttft=5 if x["traffic"] == "random" else 0) for x in slow4]) is False)
    check("the gap: judged on the times as the gap table writes them (all 30.00): no consistent order, within 1%",
          sc.gap_sentence(TIE) == (GAP_NONE.format(pct=1), None), sc.gap_sentence(TIE))
    check("the gap: two levels of one kind 0.3 % apart fail the throughput control", not sc.throughput_control(
        gap_tps(("random", 1400.0), ("texts", 1400.0), ("texts", 1404.2), ("random", 1400.0))))
    check("the gap: the kinds 0.3 % apart, each kind within 0.1 %, pass the throughput control",
          sc.throughput_control(KINDS_APART))
    ms = [m1(), m2(gap=[("random", False, 30.0), ("texts", True, 31.0), ("texts", True, 31.5), ("random", True, 30.2)])]
    check("the gap: a random level failed at L leaves the published load unchanged", sc.published(ms)[0] == 4.0)
    ms = [m1(), m2(gap=[("random", True, 30.0), ("texts", False, 31.0), ("texts", True, 31.5), ("random", True, 30.2)])]
    check("the gap: a text level failed at L: L not published", sc.published(ms)[0] == 4.76)
    low, edge = [m1(), m2()], [m1(), m2()]
    for ms_, tps in ((low, 198.0), (edge, 200.0)):  # 99 and 100 output tokens per second and per GPU
        for p in ms_[1]["passes"]:
            if p["m"] == 4.0 and p["role"] == "margin":
                p["out_tps"] = tps
    msg = refused(sc.report, full_of(low), "q", "0" * 32)
    check("the band: a run at the published load at 99 tokens/s per GPU is refused, at 100 written", msg
          and "outside the band of 100 to 2000" in msg and refused(sc.report, full_of(edge), "q", "0" * 32) is None
          and not report_of(edge)[0][0].startswith("crash"), msg)
    check("rounding: down to 0.1 and up to the cent", ["%.1f" % sc.down(x) for x in (12.66, 12.6, 11.39)]
          == ["12.6", "12.6", "11.3"] and ["%.2f" % sc.up(x) for x in (4.151, 4.15, 0.19953)] == ["4.16", "4.15", "0.20"]
          and sc.whole_up(0.1597) == 16)
    ms = search_held_off_margin()
    check("the published load among the margin's loads only: L, Lp and Lpp each failed once in the margin, the search "
          "held 6.74 (not a margin load): P1b", sc.published(ms) == (None, "it failed in at least one run at the "
                                                                    "lightest load of its margin"), sc.published(ms))
    lo = {"L": 5.66, "H": 4.04, "Lp": 6.74, "Lpp": 8.02}
    p1 = [run(1, "search", 6.73, True), run(1, "search", 5.66, True), run(1, "search", 4.04, False)]
    p2 = []
    for b in range(5):
        p1 += [run(1, "margin", 5.66, True, block=b + 1), run(1, "margin", 6.74, True, block=b + 1)]
        p2 += [run(2, "margin", 5.66, b != 2, block=b + 1), run(2, "margin", 6.74, True, block=b + 1)]
    ms = [machine(1, "machine1", p1, lo), machine(2, "machine2", p2, lo)]
    m, _ = sc.published(ms)
    f = sc.margin_fields(ms, m) if m else {}
    check("a search long level held lighter than L (6.73; Lp 6.74), L failed once: Lp, {n} 10, L 9 of 10",
          m == 6.74 and f.get("n") == 10 and f.get("m_h") == 5.66
          and (f.get("k_h"), f.get("n_h")) == (9, 10), m, f)
    ms = [m1(), m2(exits=True)]
    ms[1]["passes"][1]["holds"] = False  # machine 2 alone saw Lp fail, and the door's container did not run
    lines, m = sc.sentences(ms)
    full = [dict(x, code_md5=CODE_MD5, vllm={"0.34.0"}, router_version="0.1.17",
                 trace_md5="9" * 32, texts=["1" * 32], outliers=0) for x in ms]  # what report() reads besides
    try:
        out, notes = sc.report(full, "q", "0" * 32)
    except Exception as e:  # noqa: BLE001  (a crash fails the check)
        out, notes = ["crash: %r" % e], []
    check("one machine at the published load (no door container): Lpp, no margin sentence, a note",
          m == 5.66 and len(lines) == 1 and not any(x.startswith("- At ") for x in out)
          and any("on one machine only" in x for x in notes), lines, notes)
    return ms


# an invented client's result as a client writes one: its clock at 3,000 s for the first request; ttfts and latencies
# are differences of that clock's values
CLIENT = {"start_times": [3000.5000000012, 3000.0000000002, 3000.6445400571], "completed": 3,
          "ttfts": [0.0512345678912, 0.1234567891234, 0.3],
          "latencies": [0.7123456789123, 0.4567891234567, 5.0123456789012], "duration": 360.1234567894}


def at_clock(result, clock):
    """The same requests as the client would write them with its clock `clock` seconds further: each time is a
    difference of two values of that clock."""
    starts = [x + clock for x in result["start_times"]]
    return dict(result, start_times=starts,
                ttfts=[(s + x) - s for s, x in zip(starts, result["ttfts"])],
                latencies=[(s + x) - s for s, x in zip(starts, result["latencies"])])


def client_times_hold():
    got = sc.client_times(CLIENT)
    later = at_clock(CLIENT, 5000.0)
    return (got == {"start_times": [0.500000001, 0.0, 0.644540057], "ttfts": [0.051234568, 0.123456789, 0.3],
                    "completed": 3, "latencies": [0.712345679, 0.456789123, 5.012345679], "duration": 360.123456789}
            and later["ttfts"] != CLIENT["ttfts"] and sc.client_times(later) == got and sc.client_times(got) == got)


def d136_cases():
    """On plain data: the slow requests, the texts, the quality line; a container of no known kind."""
    ms = [m1(), m2()]
    lines, table = sc.slow_lines(ms)
    r4, r476 = ("%.1f" % sc.down(rate_of(x)) for x in (4.0, 4.76))
    check("the slow requests of the margin's 20 runs: their output tokens, the requests over 450 ms to the "
          "first token, the step budget", lines == [SLOW.format(
              runs=20, tokens="3", short="65", slow="65", ttft="20 requests took over 450 ms to the first token"),
              STEP], lines)
    check("the table per load (p99 up to 0.1 ms: 190.04 and 30.01 written 190.1 and 30.1; tokens per second "
          "down; the most in flight)", table == [SLOW_HEAD, "|---|---|---|---|---|---|---|",
                                                 "| %s | 10 | 190.1 | 30.1 | 21,000 | 1,400 | 17 |" % r4,
                                                 "| %s | 10 | 190.1 | 30.1 | 21,000 | 1,400 | 17 |" % r476], table)
    ms = [m1(), m2()]
    ms[0]["passes"][2]["slow_outs"] = [7, 7, 3]  # machine 1's first margin run at L
    check("slow requests of 3 and of 7 output tokens: \"3 to 7\", 63 of 65 at 5 or fewer",
          sc.slow_lines(ms)[0][0].startswith("In the 20 runs listed above, every request over 40 ms per output token "
                                             "had 3 to 7 output tokens (63 of 65 had 5 or fewer)"), sc.slow_lines(ms)[0])
    for mc in ms:
        for p in mc["passes"]:
            p.update(slow_outs=[], over_ttft=0)
    check("no slow request, none over 450 ms", sc.slow_lines(ms)[0][0] == "In the 20 runs listed above, "
          "no request was over 40 ms per output token, and no request took over 450 ms to the first token.",
          sc.slow_lines(ms)[0])
    ms[1]["passes"][0]["over_ttft"] = 1
    check("one request over 450 ms to the first token", sc.slow_lines(ms)[0][0].endswith(
        "and 1 request took over 450 ms to the first token."), sc.slow_lines(ms)[0])
    ms = [m1(), m2()]
    for p in ms[0]["passes"] + ms[1]["passes"]:
        if p["role"] in ("search", "gap"):
            p.update(slow_outs=[50] * 9, over_ttft=999)
    check("the slow requests of the margin's runs only (the search's and the gap's left out)",
          sc.slow_lines(ms)[0] == sc.slow_lines([m1(), m2()])[0], sc.slow_lines(ms)[0])
    for label, budgets in (("a server's log without it", [16384, None]), ("two values", [16384, 8192]),
                           ("no server log", [])):
        ms = [m1(), m2()]
        ms[1]["passes"][1]["budgets"] = budgets
        msg = refused(sc.slow_lines, ms)
        check("the step budget, %s: refused" % label, msg is not None and "one token budget" in msg, msg)
    check("the most in flight at one instant, an end before a start at that instant",
          (sc.in_flight_max([0.0, 1.0], [1.0, 1.0]), sc.in_flight_max([0.0, 0.5], [1.0, 1.0]),
           sc.in_flight_max([0.0, 0.0, 0.2, 2.0], [3.0, 0.1, 0.5, 1.0])) == (1, 2, 2),
          sc.in_flight_max([0.0, 1.0], [1.0, 1.0]))
    check("the p99 as numpy's linear method", abs(sc.percentile(list(range(1, 101)), 99) - 99.01) < 1e-9
          and sc.percentile([5.0], 99) == 5.0, sc.percentile(list(range(1, 101)), 99))
    check("times to 0.1 ms, rounded up, one number when the ends are equal, the thousands' comma",
          (sc.span_tenths([23.8775, 32.4556]), sc.span_tenths([183.9948, 183.95]), sc.span_tenths([1234.56] * 2))
          == ("23.9 to 32.5", "184.0", "1,234.6"), sc.span_tenths([23.8775, 32.4556]))
    out, _ = report_of([m1(), m2()])
    check("the table of runs with requests/s, without the role", RUNS_HEAD in out
          and "| 1 | 1 | 4 | %s | yes | 3 | 1 |" % r4 in out and not any("| margin |" in x for x in out), out[5:9])
    check("the published lines in English typography, no internal word", not not_english(
        report_of([m1(), m2()])[0]), not_english(report_of([m1(), m2()])[0]))
    for label, verdict in (("requests_sent_again", dict(VERDICT, requests_sent_again={"sent_again": 0})),
                           ("phrases.status", dict(VERDICT, phrases={"status": "frozen", "main": "x"}))):
        msg = refused(sc.quality_from, verdict)
        check("a verdict holding %s refused" % label, msg is not None and "publishable version" in msg
              and label in msg, msg)
    check("a verdict with its sentences but no internal field accepted", sc.quality_from(dict(
        VERDICT, phrases={"main": "x"})) == QUALITY)
    out = sc.report(full_of([m1(), m2()]), "q", "0" * 32, "verdict_public.json")[0]
    check("the quality line names the file given", out[-1] == "Quality: step 1's verdict_public.json (md5 "
          "00000000).", out[-1:])
    fixed2 = {"name": "step2-hybrid-x", "schedule": [{"setup": SETUP, "kind": "fixed"}]}
    msg = refused(sc.container_kind, fixed2)
    check("a container whose blocks are all fixed (no search, margin or exit block): refused, of no known kind",
          msg is not None and "no known kind" in msg, msg)
    check("the client's times: start_times counted from the level's first request, every time rounded to the "
          "nanosecond; the same from another value of the client's clock; the same when read twice",
          client_times_hold(), sc.client_times(CLIENT))
    names = (sc.block_names([{"kind": x} for x in M1_KINDS]),
             sc.block_names([{"kind": x} for x in ("margin", "margin", "exit")]))
    check("the names of the blocks: a block's kind and its rank among the blocks of that kind; none for a block of "
          "kind fixed", names == ({0: "search 1", 1: "margin 1", 2: "margin 2", 3: "exit 1", 4: "exit 2"},
                                 {0: "margin 1", 1: "margin 2", 2: "exit 1"}), names)
    check("a block's folder in a copy, its cell in the table of runs (a margin block's rank, an exit block's name), "
          "the order of the blocks (search, margin, exit, then the rank)",
          (sc.block_folder("margin 2", SETUP), sc.block_cell("margin 2"), sc.block_cell("exit 1")) == (
              "margin_2_%s" % SETUP, "2", "exit 1")
          and sorted(["exit 1", "margin 10", "margin 2", "search 1"], key=sc.block_key)
          == ["search 1", "margin 2", "margin 10", "exit 1"])


# --- folders ------------------------------------------------------------------------------------------------------
CODE_MD5 = {"modal_cost.py": "a" * 32, "search.py": "b" * 32, "modal_bench.py": "c" * 32, "kernels.py": "d" * 32,
            "nemo_eval_core.py": "e" * 32, "hybrid_trace.py": "f" * 32}
M1_KINDS = ["search", "margin", "margin", "exit", "exit", "fixed"]  # the invented machine 1 (m1_blocks)
M2_KINDS = ["margin", "margin_gap", "exit", "exit"]  # the invented machine 2 (m2_blocks)
ENGINE = "(EngineCore pid=1) INFO 12-01 08:01:00 [core.py:153] Initializing a V1 LLM engine (v0.34.0) with config"
TEXTS = {"dir": "/models/texts/x", "lines": 5500, "meta": {"file": "meta.json", "md5": "1" * 32},
         "sets": [{"file": "set_%02d.jsonl.gz" % (k + 1), "md5": "%032x" % (k + 2)} for k in range(16)]}


def lv(name, kind, role, m, n, seconds, over=0, over_ttft=0, traffic="texts", tpot=0.03, duration=360.0,
       on_time=True, c1=True, set_md5=None):
    """A level of a block folder; set_md5: the set its client's proof line names, other than its place's (rule C)."""
    return {"name": name, "kind": kind, "role": role, "traffic": traffic, "m": m, "n": n, "seconds": seconds,
            "over": over, "over_ttft": over_ttft, "tpot": tpot, "duration": duration, "on_time": on_time, "c1": c1,
            "set_md5": set_md5}


def client_log(path, x):
    """A level's client log as modal_cost.Block._client and the plugin write it: the command, then the proof line
    (bench/hybrid_trace.py), with the set of the level's place (level k takes set k) unless set_md5 names another."""
    place = int(x["name"].split("_")[1])
    cmd = ("$ /usr/local/bin/python -c import gc, sys; gc.disable(); main() bench serve --backend openai --base-url "
           "http://127.0.0.1:8000 --endpoint /v1/completions --model super --tokenizer /models/m --ignore-eos "
           "--dataset-name timed_trace --dataset-path /models/traces/t.jsonl --timed-trace-chunk-hash-size 16 "
           "--timed-trace-sec-multiplier %s --num-prompts %d --result-filename %s.json" % (x["m"], x["n"], x["name"]))
    if x["traffic"] == "random":
        proof = "hybrid_trace: no set, 0 prompts replaced, %d requests" % x["n"]
    else:
        md5 = x.get("set_md5") or TEXTS["sets"][place - 1]["md5"]
        proof = ("hybrid_trace: set md5 %s, lines read %d, prompts replaced %d of %d requests, md5 of the prompts sent "
                 "%s" % (md5, x["n"], x["n"], x["n"], hashlib.md5(("%s %d" % (md5, x["n"])).encode()).hexdigest()))
    with open(path, "w") as f:
        f.write(cmd + "\nINFO a line of the client\n" + proof + "\n")


def write_block(folder, name, levels, budgets=(16384, 16384), times=("2026-12-01 08:00:00", "2026-12-01 08:30:00")):
    """A block folder; budgets: the token budget per step each server's log names (None: a log without it);
    times: the block's start and end in its summary.json."""
    os.makedirs(os.path.join(folder, name))
    for i, budget in enumerate(budgets):
        with open(os.path.join(folder, name, "server_%d.log" % i), "w") as f:
            f.write("INFO a line of the server\n" + ("" if budget is None else SCHEDULER % budget + "\n"))
    steps, report = [], []
    for x in levels:
        steps.append({"name": x["name"], "kind": x["kind"], "role": x["role"], "traffic": x["traffic"],
                      "sec_multiplier": x["m"], "num_prompts": x["n"], "seconds": x["seconds"], "errors": 0,
                      "client_on_time": x["on_time"], "rc": 0})
        n = x["n"]
        tpots = [0.06] * x["over"] + [x["tpot"]] * (n - x["over"])
        ttfts = [0.6] * x["over_ttft"] + [0.3] * (n - x["over_ttft"])
        with open(os.path.join(folder, name, x["name"] + ".json"), "w") as f:
            json.dump({"total_output_tokens": n * 120, "total_input_tokens": n * 1800, "duration": x["duration"],
                       "completed": n, "input_lens": [1800] * n, "output_lens": [120] * n, "ttfts": ttfts,
                       "latencies": [ft + 119 * t for ft, t in zip(ttfts, tpots)], "generated_texts": ["x"] * n,
                       "start_times": [1000.0 + i * x["duration"] / n for i in range(n)]}, f)
        client_log(os.path.join(folder, name, "client_%s.log" % x["name"]), x)
        report.append({"name": x["name"], "C1": x["c1"], "C2": True, "other_ttft_outliers": 1})
    with open(os.path.join(folder, name, "summary.json"), "w") as f:
        json.dump({"steps": {"levels": steps}, "vllm_reported": [{"notes": [ENGINE]}], "start": times[0],
                   "end": times[1]}, f)
    with open(os.path.join(folder, name, "check_report.json"), "w") as f:
        json.dump({"levels": report}, f)


def write_machine(folder, run_id, start, end, kinds, blocks, state_extra=None, settings_extra=None, code=None,
                  containers=1, setup=SETUP, budgets=None):
    os.makedirs(folder)
    settings = {"name": run_id, "slo_ms": {"ttft": 450, "tpot": 40}, "trace_md5": "9" * 32, "texts": TEXTS,
                "schedule": [dict({"setup": setup, "kind": k}, **({"gap": True} if k == "margin_gap" else {}))
                             for k in kinds]}
    for b in settings["schedule"]:
        if b["kind"] == "margin_gap":
            b["kind"] = "margin"
    settings.update(settings_extra or {})
    state = {"run_id": run_id, "blocks_done": sorted(blocks), "blocks_failed": {}, "router_version": "0.1.17",
             "containers": [{"start": start, "code_md5": code or CODE_MD5}] * containers,
             "blocks_skipped": {str(b): "the exit door is closed" for b, k in enumerate(kinds)
                                if k == "exit" and b not in blocks}}
    if end:
        state["end"] = end
    state.update(state_extra or {})
    for name, obj in (("settings.json", settings), ("state.json", state)):
        with open(os.path.join(folder, name), "w") as f:
            json.dump(obj, f)
    for b, levels in blocks.items():  # budgets: {block: the servers' token budgets per step}, 16,384 by default
        write_block(folder, "block_%02d_%s" % (b, settings["schedule"][b]["setup"]), levels,
                    (budgets or {}).get(b, (16384, 16384)))


def m1_blocks():
    """Machine 1: the search (a late long level at L run again), two margin blocks, and, after its two exit blocks
    (not run), a block of kind fixed, which is never read."""
    search = [lv("fingerprint_01_m4", "fingerprint", "warmup", 4, 684, 60),
              lv("level_02_m2", "search", "search", 2, 2735, 120, over=200),
              lv("level_03_m4", "long", "search", 4, 4010, 352, on_time=False, over=50),
              lv("level_04_m4", "long", "search", 4, 4010, 352, over=4),
              lv("level_05_m3p36", "long", "search", 3.36, 4000, 295, over=60)]
    margin = [lv("warmup_01_m4", "warmup", "warmup", 4, 684, 60), lv("level_02_m4", "long", "margin", 4, 4010, 352,
                                                                     over=3, over_ttft=1),
              lv("level_03_m4p76", "long", "margin", 4.76, 4012, 418, over=2)]
    fixed = [lv("warmup_01_m4", "warmup", "warmup", 4, 684, 60), lv("level_02_m4", "long", "other", 4, 4010, 352,
                                                                     over=9),
             lv("level_03_m3p36", "long", "other", 3.36, 4000, 295, over=70)]
    return {0: search, 1: margin, 2: [dict(x, over=x["over"] + 2) for x in margin], 5: fixed}


def m2_blocks():
    """Machine 2: a margin block, then the margin block that ends with the gap."""
    margin = [lv("warmup_01_m4", "warmup", "warmup", 4, 684, 60),
              lv("level_02_m4", "long", "margin", 4, 4010, 352, over=10, over_ttft=2, duration=361.0),
              lv("level_03_m4p76", "long", "margin", 4.76, 4012, 418, over=1, duration=361.0)]
    gap = margin + [lv("level_04_m4", "long", "gap", 4, 4010, 352, over=5, traffic="random", tpot=0.0300),
                    lv("level_05_m4", "long", "gap", 4, 4010, 352, over=6, tpot=0.0310),
                    lv("level_06_m4", "long", "gap", 4, 4010, 352, over=7, tpot=0.0315),
                    lv("level_07_m4", "long", "gap", 4, 4010, 352, over=8, traffic="random", tpot=0.0302)]
    return {0: margin, 1: gap}


def slow_rows_by_hand(*folders):
    """the rows of the slow requests' table for the folders' margin runs (folders: (run folder, the places of its
    two margin blocks); level_02_m4 at m 4, level_03_m4p76 at m 4.76), computed here from the result files, apart
    from summarize_cost.py: the p99 by numpy's
    "linear" method, the most requests in flight from the sorted starts and ends (bisect), an end at an instant before
    a start at that instant; p99 up to 0.1 ms, tokens per second down."""
    def p99(v):
        a = sorted(v)
        h = (len(a) - 1) * 0.99
        f = int(h)
        return a[f] + (h - f) * (a[min(f + 1, len(a) - 1)] - a[f])

    def rng(lo, hi):
        return lo if lo == hi else "%s to %s" % (lo, hi)

    def tenths(values):
        return rng(*("%.1f" % (math.ceil(round(x * 10, 6)) / 10) for x in (min(values), max(values))))
    rows = []
    for level, rate in (("level_02_m4", "11.3"), ("level_03_m4p76", "9.5")):
        vals = []
        for folder, places in folders:
            for blk in places:
                with open(os.path.join(folder, "block_%02d_%s" % (blk, SETUP), level + ".json")) as f:
                    r = json.load(f)
                ft, lat, outs = r["ttfts"], r["latencies"], r["output_lens"]
                tp = [(x - y) / (n - 1) for y, x, n in zip(ft, lat, outs) if n > 1]
                starts = sorted(r["start_times"])
                ends = sorted(st + x for st, x in zip(r["start_times"], lat))
                flight = max(bisect.bisect_right(starts, st) - bisect.bisect_right(ends, st) for st in starts)
                vals.append((p99(ft) * 1000, p99(tp) * 1000, int(r["total_input_tokens"] / r["duration"]),
                             int(r["total_output_tokens"] / r["duration"]), flight))
        rows.append("| %s | %d | %s | %s | %s | %s | %s |" % (
            rate, len(vals), tenths([v[0] for v in vals]), tenths([v[1] for v in vals]),
            rng("{:,}".format(min(v[2] for v in vals)), "{:,}".format(max(v[2] for v in vals))),
            rng("{:,}".format(min(v[3] for v in vals)), "{:,}".format(max(v[3] for v in vals))),
            rng(str(min(v[4] for v in vals)), str(max(v[4] for v in vals)))))
    return rows


def refused(fn, *args):
    try:
        fn(*args)
    except SystemExit as e:
        return str(e)
    except Exception:  # noqa: BLE001  (a crash is not a refusal)
        return None
    return None


VERDICT = {"pass": "measure", "failed_checks": [], "tests": {"mmlu_pro": {"verdict": "reproduced"},
                                                             "gpqa": {"verdict": "reproduced"}},
           "ifbench": {"verdict": None}}


def folder_cases(work):
    a, b = os.path.join(work, "m1"), os.path.join(work, "m2")
    write_machine(a, "m1run", "2026-12-01 08:00:00", "2026-12-01 11:00:00", M1_KINDS, m1_blocks(),
                  state_extra={"margin_loads": LOADS, "blocks_retried": {"1": "a server or the router died"}})
    write_block(a, "block_01_%s.failed-20261201-090000" % SETUP, [lv("level_02_m4", "long", "margin", 4, 4010, 352,
                                                                     over=90)])
    write_machine(b, "m2run", "2026-12-01 12:00:00", "2026-12-01 15:00:00", M2_KINDS, m2_blocks(),
                  settings_extra={"margin_loads": LOADS, "door_open": False})
    for name, obj in (("prices.json", {"m1run": {"usd": 60.0}, "m2run": {"usd": 61.2}}), ("verdict.json", VERDICT)):
        with open(os.path.join(work, name), "w") as f:
            json.dump(obj, f)
    cmd = [sys.executable, "-I", "-B", os.path.join(HERE, "summarize_cost.py"), os.path.join(work, "prices.json"),
           os.path.join(work, "verdict.json"), a, b]
    p = subprocess.run(cmd, capture_output=True, text=True)
    out = p.stdout.splitlines()
    rate, rate_h = "11.3", "13.5"  # 4010 / 352 = 11.39, 4000 / 295 = 13.56, down
    p1m1, p2m2 = round(60.0 / 10800, 7), round(61.2 / 10800, 7)  # the price per second, rounded
    cost = max(math.ceil(round(p1m1 * 1e6 / (4010 * 120 / 360.0) / 0.01, 6)),
               math.ceil(round(p2m2 * 1e6 / (4010 * 120 / 361.0) / 0.01, 6))) / 100
    cost_all = max(math.ceil(round(p1m1 * 1e6 / (4010 * 1920 / 360.0) / 0.01, 6)),
                   math.ceil(round(p2m2 * 1e6 / (4010 * 1920 / 361.0) / 0.01, 6))) / 100
    slow = SLOW.format(runs=8, tokens="120", short="0", slow="36", ttft="6 requests took over 450 ms to the first token")
    rule = RULE.format(n="4,010", others=" (4,012 at 9.5 requests/s)", allowed=25, share="0.623", pct="99.4",
                       failed="")  # under the table of runs
    want = ["- " + rule, "- " + P1.format(rate=rate, cost="%.2f" % cost, cost_all="%.2f" % cost_all),
            "- " + GAP.format(pct=6, speed="slower"), "- " + slow, "- " + STEP]  # 31.55 / 30.04 - 1 = 5.03%: up
    got = [x for x in out if x.startswith("- ")]
    check("folders, end to end: the published lines (the late search level and the failed attempt left out; no margin "
          "sentence: no run of the margin at H; the slow requests' two sentences)",
          p.returncode == 0 and got == want, p.stderr[-300:], got, want)
    want_table = [SLOW_HEAD, "|---|---|---|---|---|---|---|"] + slow_rows_by_hand((a, (1, 2)), (b, (0, 1)))
    at = out.index(SLOW_HEAD) if SLOW_HEAD in out else 0
    check("folders: the slow requests' table, per load, as computed here from the result files (p99 up to "
          "0.1 ms, tokens per second down, the most in flight at one instant)", out[at:at + 4] == want_table,
          out[at:at + 4], want_table)
    row = "| %s | %s | %.2f | %.2f | %s |" % (SETUP, rate, cost_all, cost, QUALITY)  # all tokens first, as P1
    check("folders, end to end: the table row (the quality of step 1)", row in out, row,
          [x for x in out if x.startswith("| %s" % SETUP)])
    rows = ["| 4 | 11.3 | 4 | 4 | 3 to 10 | 1 to 2 | 1, 2 |", "| 4.76 | 9.5 | 4 | 4 | 1 to 4 | 0 | 1, 2 |"]
    check("folders, end to end: the table of loads on the margin's runs only (neither the search's L nor the "
          "gap's text runs), equal ends as one number, no row at H", out[2:4] == rows and out[4] == "", out[:5],
          rows)
    runs_rows = out[out.index(RUNS_HEAD) + 2:out.index("", out.index(RUNS_HEAD))] if RUNS_HEAD in out else []
    check("folders, end to end: the table of runs holds the margin's 8 runs only (no search, gap or other row), "
          "with their requests/s and without their role",
          [x.split(" | ")[1:4] for x in runs_rows] == [[b_, m_, r_] for b_ in ("1", "2")
                                                         for m_, r_ in (("4", "11.3"), ("4.76", "9.5"))] * 2
          and [x.split(" | ")[0] for x in runs_rows]
          == ["| 1"] * 4 + ["| 2"] * 4 and rate_h == "13.5", runs_rows)
    check("folders, end to end: every printed line in English typography, no internal word",
          p.returncode == 0 and not not_english(out), not_english(out))
    head = next((i for i, x in enumerate(out) if x.startswith("| gap run |")), len(out))
    gap_rows = out[head + 2:head + 6]
    check("folders, end to end: the gap table (4 rows, their kinds and slow requests)", [r.split(" | ")[1:4] for r in
                                                                                         gap_rows] == [
        ["random tokens", "5", "0"], ["WildChat", "6", "0"], ["WildChat", "7", "0"], ["random tokens", "8", "0"]],
          gap_rows)
    with open(os.path.join(work, "verdict.json"), "rb") as f:
        vmd5 = hashlib.md5(f.read()).hexdigest()
    check("folders: the quality line names the verdict given and its md5",
          "Quality: step 1's verdict.json (md5 %s)." % vmd5[:8] in out, out[-1:])
    check("folders, end to end: the Machines line: each machine's run and its price per second (the price of the "
          "container's time, rounded to 7 decimals); after it, the line of vLLM, the router, the trace and the text "
          "sets; then the quality line", "Machines: %s, %s." % (
              MACHINE.format(k=1, run_id="m1run", price="0.0055556"),
              MACHINE.format(k=2, run_id="m2run", price="0.0056667")) == out[-3] and out[-2] == PROVENANCE, out[-3:])
    rule = RULE.format(n="4,010", others=" (4,012 at 9.5 requests/s)", allowed=25, share="0.623", pct="99.4",
                       failed="")
    check("folders: the sentence under the table of runs (the requests of a run at the margin's lightest "
          "load when none is published, the other load's in parentheses; no failed run)",
          out[out.index("", out.index(RUNS_HEAD)) + 1] == "- " + rule if RUNS_HEAD in out else False,
          out[out.index(RUNS_HEAD):out.index(RUNS_HEAD) + 14] if RUNS_HEAD in out else out, rule)
    check("folders, end to end: the gap table's output tokens/s with the thousands' comma",
          "| 1 | random tokens | 5 | 0 | 30.04 | 300.0 | 1,336.7 |" in out, gap_rows)
    check("folders, end to end: notes on stderr only (C1's outliers); no other note",
          "requests C1 reports as other outliers" in p.stderr and "outliers" not in p.stdout
          and all(x.startswith("note (not published): ") for x in p.stderr.splitlines())
          and sum("other outliers" in x for x in p.stderr.splitlines()) == 2,
          p.stderr[-300:])
    sys.path.insert(0, HERE)
    import public_copy as pc
    pub = os.path.join(work, "public")
    done = pc.copy_all({"m1run": {"usd": 60.0}, "m2run": {"usd": 61.2}}, [a, b], pub)
    ca, cb = os.path.join(pub, "m1run"), os.path.join(pub, "m2run")
    q = subprocess.run(cmd[:6] + [ca, cb], capture_output=True, text=True)
    folders = ["%s_%s" % (x, SETUP) for x in ("search_1", "margin_1", "margin_2")]
    check("folders, end to end: the same output on the white list's copy (byte for byte), the notes too but C1's "
          "outliers, a note of the run folders; the copy's folders named by the blocks' kind and rank (the block of "
          "kind fixed has none); no file of the run's own",
          q.returncode == 0 and q.stdout == p.stdout
          and q.stderr.splitlines() == [x for x in p.stderr.splitlines() if "other outliers" not in x]
          and [c["blocks"] for c in done["containers"]] == [["search 1", "margin 1", "margin 2", "exit 1", "exit 2"],
                                                            ["margin 1", "margin 2", "exit 1", "exit 2"]]
          and sorted(os.listdir(ca)) == sorted(folders + [sc.COPY_RUN])
          and sorted(os.listdir(cb)) == sorted(folders[1:] + [sc.COPY_RUN])
          and not any(os.path.exists(os.path.join(c, n)) for c in (ca, cb) for n in ("state.json", "settings.json")),
          q.stderr[-300:], done)
    summ = json.load(open(os.path.join(ca, sc.COPY_RUN)))["settings"]
    check("the copy: its schedule names its blocks by their kind and rank (machine 1: its search, margin and exit "
          "blocks)", sc.container_kind(summ) == "machine1" and [(x["kind"], x["block"]) for x in summ["schedule"]]
          == [("search", "search 1"), ("margin", "margin 1"), ("margin", "margin 2"), ("exit", "exit 1"),
              ("exit", "exit 2")], summ["schedule"])
    mc_copy = sc.load_machine(cb, 2, {})
    mc_raw = sc.load_machine(b, 2, {"m2run": {"usd": 61.2}})
    check("the copy: machine 2's blocks read under their names, the same runs and the same price per second as on "
          "the run folder",
          [(p_["block"], p_["name"]) for p_ in mc_copy["passes"]] == [(p_["block"], p_["name"])
                                                                     for p_ in mc_raw["passes"]]
          and sorted({p_["block"] for p_ in mc_copy["passes"]}) == ["margin 1", "margin 2"]
          and mc_copy["price_per_s"] == mc_raw["price_per_s"], mc_copy["passes"][:1])

    def numbered_refusal():
        msg = refused(sc.load_machine, cb, 1, {})
        return msg is not None and "given as machine 1" in msg
    check("the copy: given as another machine than its own, refused", numbered_refusal(),
          refused(sc.load_machine, cb, 1, {}))
    renamed = os.path.join(work, "renamed_copy")  # machine 2's copy, its first block under another name
    shutil.copytree(cb, renamed)
    with open(os.path.join(renamed, sc.COPY_RUN)) as fh:
        run2 = json.load(fh)
    run2["settings"]["schedule"][0]["block"] = "margin 2"
    with open(os.path.join(renamed, sc.COPY_RUN), "w") as fh:
        json.dump(run2, fh)

    def named_refusal():
        msg = refused(sc.load_machine, renamed, 2, {})
        return msg is not None and "its kind and its rank" in msg
    check("the copy: a block under another name than its kind and its rank, refused", named_refusal(),
          refused(sc.load_machine, renamed, 2, {}))

    def mixed_refusal():
        msg = refused(sc.load_machines, [a, cb], {"m1run": {"usd": 60.0}})
        return msg is not None and "all run folders or all" in msg
    check("a run folder and a copy given together: refused", mixed_refusal(),
          refused(sc.load_machines, [a, cb], {"m1run": {"usd": 60.0}}))
    for label, name, test in (("the copy's machine number not checked", "copy_number", numbered_refusal),
                              ("the names of a copy's blocks not checked", "copy_name", named_refusal),
                              ("a run folder and a copy taken together", "one_kind_of_folder", mixed_refusal)):
        real = getattr(sc, name)
        before = test()
        setattr(sc, name, lambda *args: None)
        try:
            after = test()
        finally:
            setattr(sc, name, real)
        check("planted defect seen: " + label, before is True and after is not True, before, after)
    both = os.path.join(work, "both")
    write_machine(both, "both", "2026-12-01 12:00:00", "2026-12-01 15:00:00", ["margin", "margin_gap"],
                  m2_blocks(), settings_extra={"margin_loads": LOADS, "door_open": False})
    with open(os.path.join(both, sc.COPY_RUN), "w") as f:
        json.dump({"state": {"run_id": "both"}, "settings": {}}, f)
    msg = refused(sc.load_machine, both, 2, {"both": {"usd": 1.0}})
    check("a folder holding both state.json and run_summary.json is refused", msg is not None and "not both" in msg,
          msg)
    with open(os.path.join(work, "verdict_public.json"), "w") as f:
        json.dump(VERDICT, f)
    r = subprocess.run(cmd[:5] + [os.path.join(work, "verdict_public.json"), a, b], capture_output=True, text=True)
    check("the quality line names the file given, its publishable version",
          r.returncode == 0 and "Quality: step 1's verdict_public.json (md5 %s)." % vmd5[:8] in r.stdout.splitlines(),
          r.stdout[-200:])
    for label, budgets, words in (("a server log without the step budget", (16384, None), "one token budget"),
                                  ("two servers with two step budgets", (16384, 8192), "one token budget")):
        d = os.path.join(work, "budget_" + label.split()[0] + "_" + label.split()[2])
        write_machine(d, "bud", "2026-12-01 12:00:00", "2026-12-01 15:00:00", ["margin", "margin_gap"],
                      m2_blocks(), settings_extra={"margin_loads": LOADS, "door_open": False}, budgets={0: budgets})
        msg = refused(lambda: sc.report(sc.load_machines([a, d], {"m1run": {"usd": 60.0}, "bud": {"usd": 61.2}}),
                                        QUALITY, "0" * 32))
        check("%s: refused" % label, msg is not None and words in msg, msg)
    broken = os.path.join(work, "m2_fixed_broken")  # a block of kind fixed, after its exit blocks, broke twice: no
    # folder, state.json says so
    write_machine(broken, "m2broken", "2026-12-01 12:00:00", "2026-12-01 15:00:00", M2_KINDS + ["fixed"], m2_blocks(),
                  settings_extra={"margin_loads": LOADS, "door_open": False},
                  state_extra={"blocks_failed": {"4": "a server died"}, "blocks_retried": {"4": "a server died"}})
    got = sc.published(sc.load_machines([a, broken], {"m1run": {"usd": 60.0}, "m2broken": {"usd": 61.2}}))
    check("folders, end to end: a block of kind fixed, broken twice, still gives P1b, read in its state.json (its "
          "folder is not read)", got == (None, REASONS["broke"]), got)
    mc = sc.load_machine(a, 1, {"m1run": {"usd": 60.0}})
    check("folders, end to end: machine 1's block of kind fixed not read (only search, margin and exit blocks are)",
          not any(p_["role"] == "other" for p_ in mc["passes"])
          and sorted({p_["block"] for p_ in mc["passes"]}) == ["margin 1", "margin 2", "search 1"],
          sorted({p_["block"] for p_ in mc["passes"]}))

    prices = {"r": {"usd": 1.0}}
    cases = []
    one = {0: m1_blocks()[0]}
    for label, kw, extra in (("no end", {"end": None}, None), ("started again by Modal", {"containers": 2}, None),
                             ("SLO not 450/40", {"settings_extra": {"slo_ms": {"ttft": 2000, "tpot": 200}}}, None),
                             ("another setup", {"setup": "nvfp4-2x1"}, None),
                             ("a block in no list", {}, "no_list"), ("summary.json missing", {}, "no_summary"),
                             ("check_report.json missing", {}, "no_report"), ("a result file missing", {}, "no_result"),
                             ("a counted level not C1", {}, "not_c1")):
        d = os.path.join(work, "bad_" + label.replace(" ", "_").replace("/", "_").replace(".", "_"))
        args = dict(end="2026-12-01 09:00:00")
        args.update(kw)
        blocks = {} if extra == "no_list" else {0: [dict(x, c1=(extra != "not_c1")) for x in one[0]]}
        write_machine(d, "r", "2026-12-01 08:00:00", args.pop("end"), ["search"], blocks, **args)
        blk = os.path.join(d, "block_00_%s" % kw.get("setup", SETUP))
        for flag, fname in (("no_summary", "summary.json"), ("no_report", "check_report.json"),
                            ("no_result", "level_04_m4.json")):
            if extra == flag:
                os.rename(os.path.join(blk, fname), os.path.join(d, fname + ".moved"))
        cases.append((label, refused(sc.load_machine, d, 1, prices)))
    two = os.path.join(work, "two_setups")
    write_machine(two, "r", "2026-12-01 08:00:00", "2026-12-01 09:00:00", ["search"], {0: one[0]})
    with open(os.path.join(two, "settings.json")) as f:
        s2 = json.load(f)
    s2["schedule"].append({"setup": "other", "kind": "margin"})
    with open(os.path.join(two, "settings.json"), "w") as f:
        json.dump(s2, f)
    cases.append(("two setups", refused(sc.load_machine, two, 1, prices)))
    pr = {"m1run": {"usd": 60.0}, "m2run": {"usd": 61.2}}
    cases.append(("out of order", refused(sc.load_machines, [b, a], pr)))
    c2 = os.path.join(work, "m2_alone")
    write_machine(c2, "m2alone", "2026-12-01 06:00:00", "2026-12-01 07:00:00", M2_KINDS, m2_blocks(),
                  settings_extra={"margin_loads": LOADS})
    cases.append(("machine 2 first", refused(sc.load_machines, [c2, a], dict(pr, m2alone={"usd": 1.0}))))
    for label, key, value in (("code differs", "code", dict(CODE_MD5, **{"hybrid_trace.py": "0" * 32})),
                              ("router differs", "router", "0.1.18"), ("trace differs", "trace", "8" * 32),
                              ("text sets differ", "texts", None), ("vLLM differs", "vllm", None)):
        d = os.path.join(work, "diff_" + label.replace(" ", "_").replace(".", "_"))
        kw = {"settings_extra": {"margin_loads": LOADS}}
        if key == "code":
            kw["code"] = value
        if key == "router":
            kw["state_extra"] = {"router_version": value}
        if key == "trace":
            kw["settings_extra"]["trace_md5"] = value
        if key == "texts":
            kw["settings_extra"]["texts"] = dict(TEXTS, meta={"file": "meta.json", "md5": "7" * 32})
        write_machine(d, "dd", "2026-12-01 12:00:00", "2026-12-01 15:00:00", M2_KINDS, m2_blocks(), **kw)
        if key == "vllm":
            for blk in os.listdir(d):
                path = os.path.join(d, blk, "summary.json")
                if os.path.exists(path):
                    s = json.load(open(path))
                    s["vllm_reported"] = [{"notes": [ENGINE.replace("v0.34.0", "v0.33.0")]}]
                    json.dump(s, open(path, "w"))
        cases.append((label, refused(sc.load_machines, [a, d], dict(pr, dd={"usd": 1.0}))))
    # a recorded verdict: the one the holding rule gives here is accepted, the other one refused
    rv = os.path.join(work, "recorded_verdict")
    write_machine(rv, "dd", "2026-12-01 12:00:00", "2026-12-01 15:00:00", M2_KINDS, m2_blocks(),
                  settings_extra={"margin_loads": LOADS})
    path = os.path.join(rv, "block_00_%s" % SETUP, "summary.json")
    with open(path) as f:
        summ = json.load(f)
    verdicts = {}
    for value in (True, False):
        first = next(x for x in summ["steps"]["levels"] if x["kind"] == "long")
        first["holds"] = value
        with open(path, "w") as f:
            json.dump(summ, f)
        verdicts[value] = refused(sc.load_machines, [a, rv], dict(pr, dd={"usd": 1.0}))
    wrong = [v for v in verdicts.values() if v]
    check("a recorded verdict: the rule's own accepted, the other refused", len(wrong) == 1
          and "recorded verdict" in wrong[0], verdicts)
    dry = os.path.join(work, "dry_run")
    write_machine(dry, "dryrun", "2026-12-01 05:00:00", "2026-12-01 07:00:00", ["search", "margin_gap"],
                  {0: m1_blocks()[0], 1: m1_blocks()[1]}, state_extra={"margin_loads": LOADS})
    cases.append(("two machine 1 (the dry run given too)", refused(sc.load_machines, [dry, a, b],
                                                                   dict(pr, dryrun={"usd": 20.0}))))
    exits = [lv("warmup_01_m4", "warmup", "warmup", 4, 684, 60), lv("level_02_m5p66", "long", "exit", 5.66, 4000, 517)]
    alone = {"door": (["exit"] * 5, {k: exits for k in range(5)}, {"margin_loads": LOADS, "door_open": True})}
    for kind, (kinds, blocks, extra) in alone.items():
        d = os.path.join(work, kind + "_alone")
        write_machine(d, kind, "2026-12-01 12:00:00", "2026-12-01 13:00:00", kinds, blocks, settings_extra=extra)
        cases.append(("the %s container without machine 2" % kind, refused(sc.load_machines, [a, d],
                                                                           dict(pr, **{kind: {"usd": 1.0}}))))
    blocks = m2_blocks()
    del blocks[1]  # machine 2's last margin block, with the gap, cut by the container's time
    cut = os.path.join(work, "cut")
    write_machine(cut, "cut", "2026-12-01 12:00:00", "2026-12-01 18:15:00", M2_KINDS, blocks,
                  settings_extra={"margin_loads": LOADS, "door_open": False},
                  state_extra={"blocks_cut": {"1": "not enough container time left to start this block"}})
    cases.append(("a block cut by the container's time", refused(sc.load_machine, cut, 2, {"cut": {"usd": 1.0}})))
    te = os.path.join(work, "texts_stop")  # its first block stopped for lack of text sets, the rest skipped
    write_machine(te, "te", "2026-12-01 12:00:00", "2026-12-01 13:00:00", ["margin", "margin_gap"], {},
                  settings_extra={"margin_loads": LOADS, "door_open": False},
                  state_extra={"blocks_cut": {"0": "texts exhausted: level 12 would need text set 17"},
                               "stopped": "texts exhausted: level 12 would need text set 17",
                               "blocks_skipped": {"1": "the machine stopped"}})
    cases.append(("a stop for lack of text sets", refused(sc.load_machine, te, 2, {"te": {"usd": 1.0}})))
    for label, extra in (("other margin loads", {"margin_loads": {"L": 3.36, "H": 2.83, "Lp": 4.0, "Lpp": 4.76}}),
                         ("other settings (the router's policy)", {"router": {"policy": "round_robin"}})):
        d = os.path.join(work, "q2_" + label.split()[1])
        write_machine(d, "q2", "2026-12-01 12:00:00", "2026-12-01 15:00:00", M2_KINDS, m2_blocks(),
                      settings_extra=dict({"margin_loads": LOADS, "door_open": False}, **extra))
        cases.append((label, refused(sc.load_machines, [a, d], dict(pr, q2={"usd": 1.0}))))
    cases.append(("step 1's verdict not the measure's", refused(sc.quality_from, dict(VERDICT, **{"pass": "dry_run"}))))
    q = subprocess.run([sys.executable, "-I", "-B", os.path.join(HERE, "summarize_cost.py")], capture_output=True)
    cases.append(("no arguments", "usage" if q.returncode != 0 else None))
    words = {"no end": "did not end", "started again by Modal": "started again", "SLO not 450/40": "SLO",
             "another setup": "one setup only", "a block in no list": "neither finished", "summary.json missing":
             "summary.json is missing", "check_report.json missing": "check_report.json", "a result file missing":
             "level_04_m4.json is missing", "a counted level not C1": "not C1 and C2", "two setups": "one setup only",
             "out of order": "order of their start", "machine 2 first": "machine 1, then machine 2",
             "code differs": "different code_md5",
             "router differs": "different router_version", "trace differs": "different trace_md5",
             "text sets differ": "different texts", "vLLM differs": "different vllm",
             "two machine 1 (the dry run given too)": "machine 1, then machine 2",
             "the door container without machine 2": "machine 1, then machine 2",
             "a block cut by the container's time": "blocks cut",
             "a stop for lack of text sets": "blocks cut", "other margin loads": "are not machine 1's",
             "other settings (the router's policy)": "different settings: router",
             "step 1's verdict not the measure's": "not the measure's", "no arguments": "usage"}
    for label, message in cases:
        check("refused: " + label, message is not None and words[label] in message, message)

    # the last valid attempt on folders: a search level late then run again (above); a search's levels in conflict;
    # a margin rerun
    rr = os.path.join(work, "attempts")
    write_machine(rr, "attempts", "2026-12-01 08:00:00", "2026-12-01 10:00:00", ["search", "margin", "exit"], {
        0: [lv("fingerprint_01_m4", "fingerprint", "warmup", 4, 684, 60),
            lv("level_02_m4", "long", "search", 4, 4010, 352, over=60), lv("level_03_m3p36", "long", "search", 3.36,
                                                                          4000, 295, over=3),
            lv("level_04_m3p36", "long", "search", 3.36, 4000, 295, over=70),
            lv("level_05_m4", "long", "search", 4, 4010, 352, over=2)],
        1: [lv("warmup_01_m4", "warmup", "warmup", 4, 684, 60),
            lv("level_02_m4", "long", "margin", 4, 4010, 352, over=1, on_time=False),
            lv("level_03_m4", "long", "margin", 4, 4010, 352, over=2),
            lv("level_04_m4p76", "long", "margin", 4.76, 4012, 418, over=3)]}, settings_extra={"margin_loads": LOADS})
    mc = sc.load_machine(rr, 1, {"attempts": {"usd": 10.0}})
    reps = sorted((p["m"], p["holds"]) for p in mc["passes"] if p["role"] == "search")
    margins = [(p["m"], p["over_tpot"]) for p in mc["passes"] if p["role"] == "margin"]
    check("a search's levels in conflict count by their last attempt", reps == [(3.36, False), (4, True)], reps)
    check("in a margin, every valid run counts, the late one not", margins == [(4, 2), (4.76, 3)], margins)


SEARCH_BLOCK = [lv("fingerprint_01_m4", "fingerprint", "warmup", 4, 684, 60),
                lv("level_02_m2", "search", "search", 2, 2735, 120, over=200),
                lv("level_03_m4", "long", "search", 4, 4010, 352, over=4),
                lv("level_04_m3p36", "long", "search", 3.36, 4000, 295, over=60)]  # machine 1's search block


class Folders:
    """Machine 1 (a clean search: a short level, L held, H failed; one margin block; then a block of kind fixed, which
    is never read) and machine 2 (one margin block, the gap; or with L failed in its first margin block), read by the
    real summarize_cost.py in this process, so that planted defects can patch it."""

    def __init__(self, work):
        self.work = work
        self.a, self.b, self.b_lfail = (os.path.join(work, "fx_" + x) for x in ("m1", "m2", "m2_lfail"))
        write_machine(self.a, "t1run", "2026-12-01 08:00:00", "2026-12-01 11:00:00", ["search", "margin", "fixed"],
                      {0: SEARCH_BLOCK, 1: m1_blocks()[1], 2: m1_blocks()[5]}, state_extra={"margin_loads": LOADS})
        write_machine(self.b, "t2run", "2026-12-01 12:00:00", "2026-12-01 15:00:00", ["margin", "margin_gap"],
                      m2_blocks(), settings_extra={"margin_loads": LOADS, "door_open": False})
        lfail = m2_blocks()
        lfail[0] = [lfail[0][0], dict(lfail[0][1], over=40), lfail[0][2]]  # machine 2 failed L once: Lp published
        write_machine(self.b_lfail, "t2lfail", "2026-12-01 12:00:00", "2026-12-01 15:00:00",
                      ["margin", "margin_gap"], lfail,
                      settings_extra={"margin_loads": LOADS, "door_open": False})
        self.prices = {"t1run": {"usd": 60.0}, "t2run": {"usd": 61.2}, "t2lfail": {"usd": 61.2}}
        self.verdict_md5 = "0" * 32  # folder_fixture sets the md5 of the verdict file it writes
        self.verdict_file = "fx_verdict.json"  # the name of that file, which the quality line gives

    def tables(self, *folders):
        """(published lines and tables, notes, the refusal's message or None)."""
        try:
            out, notes = sc.report(sc.load_machines(list(folders), self.prices), QUALITY, self.verdict_md5,
                                   self.verdict_file)
            return out, notes, None
        except SystemExit as e:
            return [], [], str(e)
        except Exception as e:  # noqa: BLE001  (a crash is neither a table nor a refusal)
            return ["crash: %r" % e], [], None


def folder_fixture(work):
    """The folders of the planted defects, and their verdict file."""
    f = Folders(work)
    with open(os.path.join(work, f.verdict_file), "w") as fh:
        json.dump(VERDICT, fh)
    with open(os.path.join(work, f.verdict_file), "rb") as fh:
        f.verdict_md5 = hashlib.md5(fh.read()).hexdigest()
    return f


def planted(ms_unused, f):
    """Each planted defect must make its own check fail. f: the folders of folder_fixture."""
    out = []

    def case(label, patch_name, fake, test):
        """The test holds on the real code, and not with the defect."""
        before = test()
        real = getattr(sc, patch_name)
        setattr(sc, patch_name, fake)
        try:
            after = test()
        except Exception as e:  # noqa: BLE001  (a crash also shows the defect)
            after = "crash: %r" % e
        finally:
            setattr(sc, patch_name, real)
        out.append(("planted defect seen: " + label, before is True and after is not True, before, after))
    real_counted, real_gap = sc.counted, sc.gap_sentence
    real_costs = sc.costs
    lfail = [m1(), m2(l_fail=True)]  # Lp published; one step heavier, L: the margin's 10 runs, 9 held
    case("a search run counted in the published counts", "margin_runs", lambda machines: [
        p for p in real_counted(machines) if p["role"] in ("margin", "exit", "search")],
        lambda: (sc.margin_fields(lfail, 4.76)["k_h"], sc.margin_fields(lfail, 4.76)["n_h"]) == (9, 10))
    case("a gap run counted in the published counts", "margin_runs", lambda machines: [
        p for p in real_counted(machines) if p["role"] in ("margin", "exit", "gap")],
        lambda: (sc.margin_fields(lfail, 4.76)["k_h"], sc.margin_fields(lfail, 4.76)["n_h"]) == (9, 10))
    case("the published load blind to the gap's text runs", "counted", lambda machines: [
        p for p in real_counted(machines) if p["role"] != "gap"],
        lambda: sc.published([m1(), m2(gap=[("random", True, 30.0), ("texts", False, 31.0), ("texts", True, 31.5),
                                              ("random", True, 30.2)])])[0] == 4.76)

    def first_pair(levels):
        r, t = levels[0]["mean_tpot_ms"], levels[1]["mean_tpot_ms"]
        return ((sc.GAP.format(pct=1, speed="slower"), "lower") if r < t
                else (sc.GAP.format(pct=1, speed="faster"), "higher"))
    case("the gap sentence on the first pair only", "gap_sentence", first_pair,
         lambda: sc.gap_sentence([{"traffic": "random", "mean_tpot_ms": 30.0}, {"traffic": "texts", "mean_tpot_ms": 31.0},
                                  {"traffic": "texts", "mean_tpot_ms": 29.0}, {"traffic": "random", "mean_tpot_ms": 32.0}])
         [1] is None)

    def lowest(machines, m):
        price = {mc["k"]: mc["price_per_s"] for mc in machines}
        runs = [p for p in sc.counted(machines) if p["m"] == m]
        return (min(sc.up(price[p["k"]] * 1e6 / p["out_tps"]) for p in runs),
                min(sc.up(price[p["k"]] * 1e6 / (p["out_tps"] + p["in_tps"])) for p in runs))
    two = [m1(), m2()]
    two[1]["passes"][2]["out_tps"] = 700.0  # one run at L at half the throughput: the highest cost is its
    case("the lowest cost instead of the highest", "costs", lowest, lambda: sc.costs(two, 4.0)[0] == sc.up(
        PRICE * 1e6 / 700.0))

    def any_load(machines):  # the published load over every load played, not only the margin's
        runs = sc.counted(machines)
        failed = [p["m"] for p in runs if p["holds"] is False]
        held = {}
        for p in runs:
            held.setdefault(p["m"], []).append(p["holds"])
        ok = [m for m, hs in held.items() if all(hs) and m > max(failed)]
        return (min(ok), None) if ok else (None, sc.NO_LIMIT)
    case("the published load outside the margin's loads", "published", any_load,
         lambda: sc.published(search_held_off_margin()) == (None, sc.MARGIN_FAIL))

    def all_four(levels):  # the control on the four levels together
        tps = [x["out_tps"] for x in levels]
        return bool(tps) and max(tps) / min(tps) - 1 <= 0.002
    case("the gap's throughput control across the kinds", "throughput_control", all_four,
         lambda: sc.throughput_control(KINDS_APART))

    # more frozen texts
    case("a range of equal ends written as two numbers", "span", lambda lo, hi: "%d to %d" % (lo, hi),
         lambda: "over 450 ms to the first token: 1;" in sc.sentences(lfail)[0][1])
    real_published = sc.published

    def old_fallback(machines):  # the old code: "no run gave a limit" when no reason applies
        m, reason = real_published(machines)
        return (m, reason) if (m, reason) != (None, None) else (None, "no run gave a limit")
    case("the old fallback reason when no reason is foreseen", "published", old_fallback,
         lambda: sc.sentences(lighter_search_fail())[0] == [])

    def alphabetical(verdict):  # the old cell
        tests = verdict.get("tests") or {}
        names = {"mmlu_pro": "MMLU-Pro", "gpqa": "GPQA Diamond"}
        return "; ".join(["%s %s" % (names.get(t, t), tests[t]["verdict"]) for t in sorted(tests)]
                         + ["IFBench no verdict"])
    case("the quality in alphabetical order", "quality_from", alphabetical, lambda: sc.quality_from(VERDICT) == QUALITY)
    real_report = sc.report

    def french_percent(machines, quality, verdict_md5):  # the old spacing: "19 % above"
        lines, notes = real_report(machines, quality, verdict_md5)
        return [re.sub(r"(\d)%", r"\1 %", x) for x in lines], notes
    case("a space before the percent sign", "report", french_percent,
         lambda: not not_english(report_of(door_case())[0]))

    def as_measured(levels):  # the gap sentence on the times as measured, which the gap table rounds
        r = [x["mean_tpot_ms"] for x in levels if x["traffic"] == "random"]
        t = [x["mean_tpot_ms"] for x in levels if x["traffic"] == "texts"]
        if max(r) < min(t):
            return sc.GAP.format(pct=1, speed="slower"), "lower"
        if min(r) > max(t):
            return sc.GAP.format(pct=1, speed="faster"), "higher"
        return sc.GAP_NONE.format(pct=1), None
    case("the gap sentence on the times as measured, not as written", "gap_sentence", as_measured,
         lambda: sc.gap_sentence(TIE)[1] is None)
    # a block of another kind than search, margin and exit read: machine 1's block of kind fixed gives runs on the run
    # folders that its copy does not have
    import public_copy as pc
    pc.copy_all(f.prices, [f.a, f.b], os.path.join(f.work, "planted_public"))
    pub = [os.path.join(f.work, "planted_public", x) for x in ("t1run", "t2run")]
    plain = f.tables(f.a, f.b)[0]

    def same_runs_on_copy():  # the runs read on the run folders are the copy's
        def runs(folders):
            return [(p["k"], p["block"], p["name"]) for mc in sc.load_machines(folders, f.prices)
                    for p in mc["passes"]]
        return runs([f.a, f.b]) == runs(pub)
    case("a block of another kind read (machine 1's block of kind fixed)", "READ", sc.READ + ("fixed",),
         same_runs_on_copy)

    # the names of the blocks: machine 2's first margin block is "margin 1", written 1 in the table of runs
    real_names = sc.block_names
    row = "| 2 | 1 | 4 | 11.3 | yes | 10 | 2 |"

    def by_place(schedule, kinds=None):  # a block named by its place in the schedule, not by its rank in its kind
        return {b: "%s %d" % (name.split()[0], b) for b, name in real_names(schedule, kinds).items()}
    case("the blocks named by their place in the schedule", "block_names", by_place,
         lambda: row in plain and row in f.tables(f.a, f.b)[0] and f.tables(*pub)[0] == plain)
    case("the table of runs writing a margin block's whole name", "block_cell", lambda name: name,
         lambda: row in f.tables(f.a, f.b)[0])

    # the slow requests
    real_slow = sc.slow_lines

    def every_run(machines):  # the slow requests read over every run that counts for the published load
        real_margin = sc.margin_runs
        sc.margin_runs = sc.counted
        try:
            return real_slow(machines)
        finally:
            sc.margin_runs = real_margin
    searched = [m1(), m2()]
    for p in searched[0]["passes"] + searched[1]["passes"]:
        if p["role"] in ("search", "gap"):
            p.update(slow_outs=[50] * 9, over_ttft=999)
    case("the slow requests read over every run (the search's and the gap's)", "slow_lines", every_run,
         lambda: sc.slow_lines(searched)[0] == sc.slow_lines([m1(), m2()])[0])
    case("the p99 rounded down", "span_tenths", lambda values: sc.SPAN.format(
        lo="%.1f" % sc.down(min(values)), hi="%.1f" % sc.down(max(values))) if min(values) != max(values)
        else "%.1f" % sc.down(min(values)), lambda: "| 190.1 | 30.1 |" in sc.slow_lines([m1(), m2()])[1][2])

    def start_first(starts, latencies):  # a start before an end at one instant
        now = most = 0
        for _, change in sorted([(s_, 1) for s_ in starts] + [(s_ + x, -1) for s_, x in zip(starts, latencies)],
                                key=lambda e: (e[0], -e[1])):
            now += change
            most = max(most, now)
        return most
    case("the most in flight with a start before an end at one instant", "in_flight_max", start_first,
         lambda: sc.in_flight_max([0.0, 1.0], [1.0, 1.0]) == 1)
    two = os.path.join(f.work, "planted_two_budgets")
    write_machine(two, "two_budgets", "2026-12-01 12:00:00", "2026-12-01 15:00:00", ["margin", "margin_gap"],
                  m2_blocks(), settings_extra={"margin_loads": LOADS, "door_open": False}, budgets={0: (16384, 8192)})
    prices_two = dict(f.prices, two_budgets={"usd": 61.2})
    real_budgets = sc.step_budgets
    case("one server's step budget read, the other's ignored", "step_budgets", lambda folder: real_budgets(folder)[:1],
         lambda: refused(lambda: sc.report(sc.load_machines([f.a, two], prices_two), QUALITY, "0" * 32)) is not None)

    # the texts
    case("the old P1 (MLPerf's name, the output tokens' cost first)", "P1", (
        "{setup} sustains {rate} requests/s within the SLO under MLPerf's early-stopping rule (p99 TTFT <= 450 ms, "
        "p99 TPOT <= 40 ms), at ${cost} per million output tokens (${cost_all} per million tokens, input and output)."),
        lambda: "under the early-stopping rule (" in sc.sentences([m1(), m2()])[0][0]
        and ", input and output ($" in sc.sentences([m1(), m2()])[0][0])
    case("the gap sentence without its end", "GAP", "Real text or random tokens: on one server start, two runs of each "
         "gave about the same number of slow requests, and a mean time per output token within {pct}% "
         "(real text slightly {speed}).", lambda: sc.gap_sentence(
             [{"traffic": "random", "mean_tpot_ms": 1.0}] * 2 + [{"traffic": "texts", "mean_tpot_ms": 2.0}] * 2)[0]
         == GAP.format(pct=100, speed="slower"))
    case("the old table of runs (the role, no requests/s)", "RUNS_HEAD", "| machine | block | role | load (m) | held | "
         "over 40 ms per output token | over 450 ms to the first token |", lambda: RUNS_HEAD in report_of(
             [m1(), m2()])[0])

    # the quality line and the verdict's internal fields
    case("a verdict with internal fields accepted", "VERDICT_INTERNAL", (), lambda: refused(
        sc.quality_from, dict(VERDICT, requests_sent_again={})) is not None)
    case("the quality line naming verdict.json whatever the file", "QUALITY", "Quality: step 1's verdict.json (md5 "
         "{md5}).", lambda: sc.report(full_of([m1(), m2()]), "q", "0" * 32, "verdict_public.json")[0][-1]
         == "Quality: step 1's verdict_public.json (md5 00000000).")

    del real_gap, real_costs
    return out


def second_pass_cases():
    """The sentence under the table of runs (the early-stopping rule against the p99), its texts
    and its notes; the Machines line and the line after it; the figure's columns in P1's order; the slow sentence's
    "runs listed above". Returns the planted defects, (label, seen, details), each patched in summarize_cost.py and
    undone."""
    planted = []
    rate4 = "%.1f" % sc.down(rate_of(4.0))
    one = [m1(), m2(l_fail=True)]  # machine 2's margin run at L failed (40 over 40 ms, p99 30.01 ms): Lp published
    want_one = RULE.format(n="4,005", others="", allowed=25, share="0.624", pct="99.4", failed=(
        ": the run that failed at %s requests/s had its p99 time per output token under 40 ms, but 40 requests over "
        "it" % rate4))
    check("the sentence under the table of runs, one failed run (its p99 under 40 ms)",
          sc.rule_sentence(one, 4.76) == (want_one, None), sc.rule_sentence(one, 4.76), want_one)
    two = [m1(), m2(l_fail=True)]
    two[0]["passes"][4].update(holds=False, over_tpot=30)  # machine 1's margin run at L, block 2, failed too
    want_two = RULE.format(n="4,005", others="", allowed=25, share="0.624", pct="99.4", failed=RULE_FAILED.format(
        count="two", rate=rate4, overs="30 and 40"))
    check("two failed runs at one load, in the order of the table of runs (machine, block)",
          sc.rule_sentence(two, 4.76) == (want_two, None), sc.rule_sentence(two, 4.76), want_two)
    out, _ = report_of(two)
    at = out.index("", out.index(RUNS_HEAD)) if RUNS_HEAD in out else 0
    check("the sentence right under the table of runs, a line apart, then the figure's table",
          out[at:at + 4] == ["", "- " + want_two, "", FIGURE_HEAD], out[at:at + 4])
    over = [m1(), m2(l_fail=True)]
    over[1]["passes"][6]["p99_tpot_ms"] = 45.0  # the failed run's p99 over 40 ms: nothing to explain
    got = sc.rule_sentence(over, 4.76)
    check("a failed run with its p99 over 40 ms: the rule only, and a note",
          got[0] == RULE.format(n="4,005", others="", allowed=25, share="0.624", pct="99.4", failed="")
          and got[1] is not None and "says the rule only" in got[1], got)
    odd = [m1(), m2()]
    odd[1]["passes"][0]["completed"] = 2000  # a run allowed another number of requests over a limit
    got = sc.rule_sentence(odd, 4.0)
    check("runs allowed different numbers of requests over a limit: no sentence, a note",
          got[0] is None and got[1] is not None and "no sentence under the table of runs" in got[1], got)
    check("no run in the table of runs: no sentence", sc.rule_sentence([], None) == (None, None))
    out, _ = report_of([m1(), m2()])
    check("the figure's table: all tokens first, as in P1", FIGURE_HEAD in out
          and any(x.startswith("| %s |" % SETUP) and x.split(" | ")[2:4] == ["%.2f" % sc.costs([m1(), m2()], 4.0)[1],
                                                                            "%.2f" % sc.costs([m1(), m2()], 4.0)[0]]
                  for x in out), [x for x in out if x.startswith("| setup") or x.startswith("| %s" % SETUP)])
    machines_line = "Machines: %s." % ", ".join(MACHINE.format(k=k, run_id="r%d" % k, price="0.0044694")
                                                for k in (1, 2))
    check("the Machines line: each machine's run and its price per second, said rounded; after it, the line of vLLM, "
          "the router, the trace and the text sets; then the quality line",
          out[-3:-1] == [machines_line, PROVENANCE] and out[-1].startswith("Quality: "), out[-3:])

    def case(label, name, fake, test):
        before = test()
        real = getattr(sc, name)
        setattr(sc, name, fake)
        try:
            after = test()
        except Exception as e:  # noqa: BLE001  (a crash also shows the defect)
            after = "crash: %r" % e
        finally:
            setattr(sc, name, real)
        planted.append(("planted defect seen: " + label, before is True and after is not True, before, after))
    case("the sentence under the table of runs without its failed run", "RULE_FAILED_ONE", "",
         lambda: sc.rule_sentence(one, 4.76) == (want_one, None))
    case("the sentence under the table of runs without its failed runs", "RULE_FAILED", "",
         lambda: sc.rule_sentence(two, 4.76) == (want_two, None))
    case("the figure's columns in their old order", "FIGURE_HEAD",
         "| setup | max_rate_within_slo_rps | cost_per_m_output_tokens_usd | cost_per_m_tokens_usd | quality (step 1) |",
         lambda: FIGURE_HEAD in report_of([m1(), m2()])[0])
    case("the client's times not rounded to the nanosecond", "TIME_DECIMALS", 17, client_times_hold)
    case("the Machines line without \"rounded to 7 decimals\"", "MACHINE", "machine {k} {run_id} (${price} per second)",
         lambda: machines_line in report_of([m1(), m2()])[0])
    case("the line after the Machines line without the trace", "PROVENANCE",
         "vLLM {vllm}; vllm-router {router}; text sets meta {texts}.", lambda: PROVENANCE in report_of([m1(), m2()])[0])
    case("the slow requests' sentence on \"the 20 published runs\"", "SLOW",
         "In the {runs} published runs, every request over 40 ms per output token had {tokens} output tokens "
         "({short} of {slow} had 5 or fewer), and {ttft}.",
         lambda: sc.slow_lines([m1(), m2()])[0][0].startswith("In the 20 runs listed above, "))
    return planted


def main():
    work = sys.argv[1]
    if os.listdir(work):
        raise SystemExit("the work folder must be empty")
    ms = core_cases()
    d136_cases()
    folder_cases(work)
    f = folder_fixture(work)
    for x in planted(ms, f) + second_pass_cases():
        CHECKS.append((x[0], x[1], x[2:]))
    for name, ok, details in CHECKS:
        print("%-100s %s %s" % (name, "ok" if ok else "FAILED", " ".join(str(d)[:300] for d in details)
                                if not ok else ""))
    print("%d checks, %d failed" % (len(CHECKS), sum(not ok for _, ok, _ in CHECKS)))
    sys.exit(0 if all(ok for _, ok, _ in CHECKS) else 1)


if __name__ == "__main__":
    main()
