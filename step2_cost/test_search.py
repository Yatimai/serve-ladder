"""step2_cost: test search.py with invented servers, before any measurement: a server whose limit is known must be
found within one ratio step, on the safe side; the edges (always holding, never holding), a long level that
disagrees with its search level, an inversion, errors and a client that cannot keep up must end as written; a late
level runs once more, levels in conflict run once more, extra long levels until a
failure (or a hold), the bounds m_min and m_max each tested once before giving up; "not held" judged by a long
level at m_max;
MLPerf's early stopping: its thresholds, the search levels judged by the share, the long ones by MLPerf, and the
per-request counts.
Usage: python3 -I -B test_search.py   (exit code 0 if every case behaves as expected)
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import search  # noqa: E402

SLO = {"ttft": 450, "tpot": 40}
P = {"m_start": 2, "m_min": 0.25, "m_max": 64, "ratio": 1.1, "max_extra_long": 2}


def server(limit, overrides=None):
    """Holds exactly when m >= limit; overrides[(m, kind)] replaces the result of that level."""
    calls = []

    def measure(m, kind):
        calls.append((m, kind))
        if overrides and (m, kind) in overrides:
            v = overrides[(m, kind)]
            if isinstance(v, list):  # one result per attempt, the last one repeated
                return dict(v.pop(0) if len(v) > 1 else v[0])
            return dict(v)
        ok = m >= limit
        return hold() if ok else fail()
    return measure, calls


def fail():
    """4,000 requests, 4,000 over the first-token limit (the counts of the holding rule)."""
    return {"errors": 0, "client_on_time": True, "completed": 4000, "over_ttft": 4000, "over_tpot": 0}


def hold():
    return {"errors": 0, "client_on_time": True, "completed": 4000, "over_ttft": 0, "over_tpot": 0}


def main():
    checks = []
    for limit in (0.3, 0.77, 1.0, 1.37, 5.5, 40):
        measure, calls = server(limit)
        r = search.search(measure, P, SLO)
        good = r["status"] == "ok" and limit <= r["m_limit"] <= limit * P["ratio"] * 1.01 \
            and r["m_next_heavier"] < limit and all(search.round3(m) == m for m, _ in calls)
        checks.append(("limit %s found within one step" % limit, good, r["m_limit"], len(calls)))
    measure, calls = server(0.1)
    r = search.search(measure, P, SLO)
    checks.append(("always holding: m_min tested, beyond_range, bound", r["status"] == "beyond_range"
                   and (0.25, "search") in calls and r["m_bound"] == 0.25 and calls[-1] == (0.25, "long"), r["m_bound"]))
    measure, calls = server(100)
    r = search.search(measure, P, SLO)
    checks.append(("never holding: m_max tested, not_held", r["status"] == "not_held" and (64, "search") in calls))
    measure, calls = server(0.26)
    r = search.search(measure, P, SLO)
    checks.append(("limit just above m_min: m_min fails, found", r["status"] == "ok" and r["m_limit"] >= 0.26
                   and (0.25, "search") in calls, r["m_limit"]))

    # a search finding m_hold = 1.09 (limit 1.05), whose long level fails: the next lighter long level must decide
    measure, calls = server(1.05)
    first = search.search(measure, P, SLO)
    m_hold = first["m_limit"]
    measure, calls = server(1.05, {(m_hold, "long"): fail()})
    r = search.search(measure, P, SLO)
    checks.append(("long level at m_hold fails: one lighter", r["status"] == "ok"
                   and r["m_limit"] == search.round3(m_hold * P["ratio"]) and r["m_next_heavier"] == m_hold,
                   r["m_limit"], m_hold))
    # both long levels hold: one heavier
    m_fail = first["m_next_heavier"]
    measure, calls = server(1.05, {(m_fail, "long"): hold()})
    r = search.search(measure, P, SLO)
    checks.append(("both long levels hold: one heavier", r["status"] == "ok" and r["m_limit"] == m_fail
                   and r["m_next_heavier"] == search.round3(m_fail / P["ratio"]), r["m_limit"]))
    # inversion: the lighter long level fails, the heavier one holds
    measure, calls = server(1.05, {(m_hold, "long"): fail(), (m_fail, "long"): hold()})
    checks.append(("inversion: unclear", search.search(measure, P, SLO)["status"] == "unclear"))
    # extra levels run out: every long level fails
    measure, calls = server(1.05, {(m, "long"): fail() for m in (m_hold, search.round3(m_hold * 1.1),
                                                                 search.round3(search.round3(m_hold * 1.1) * 1.1))})
    r = search.search(measure, P, SLO)
    checks.append(("extra long levels run out: unclear", r["status"] == "unclear"
                   and sum(1 for _, k in calls if k == "long") == 2 + P["max_extra_long"]))
    # errors and a client that cannot keep up stop the search
    measure, calls = server(0.6, {(1, "search"): dict(hold(), errors=3)})
    r = search.search(measure, P, SLO)
    checks.append(("errors stop the search", r["status"] == "errors" and calls[-1] == (1, "search")))
    measure, calls = server(0.2, {(0.5, "search"): dict(hold(), client_on_time=False)})
    r = search.search(measure, P, SLO)
    late = [x for x in r["levels"] if x["holds"] is None]
    checks.append(("client late twice in a row stops the search, bound kept", r["status"] == "client_limit"
                   and [x["m"] for x in late] == [0.5, 0.5] and calls.count((0.5, "search")) == 2 and r["m_bound"] == 1
                   and calls[-1] == (1, "long"), r["m_bound"]))
    measure, calls = server(0.4, {(0.5, "search"): [dict(hold(), client_on_time=False), hold()]})
    r = search.search(measure, P, SLO)
    checks.append(("client late once: the level runs again and counts", r["status"] == "ok"
                   and calls.count((0.5, "search")) == 2 and r["m_limit"] < 0.5 and r["levels"][2]["holds"] is None
                   and r["levels"][3]["holds"] is True, r["status"], r["m_limit"]))
    # a search whose short levels aim too light: the long levels go on until one fails
    P5 = dict(P, ratio=1.4, max_extra_long=5)
    biased = {(m, "search"): fail() for m in (2, 4, 5.66)}
    measure, calls = server(2.5, biased)
    r = search.search(measure, P5, SLO)
    longs = [m for m, k in calls if k == "long"]
    checks.append(("all long levels hold: heavier ones until one fails", r["status"] == "ok"
                   and longs == [6.73, 5.66, 4.04, 2.89, 2.06] and r["m_limit"] == 2.89 and r["m_next_heavier"] == 2.06,
                   longs, r["m_limit"]))
    measure, calls = server(0.5, biased)
    r = search.search(measure, P5, SLO)
    checks.append(("all long levels hold up to the last extra one: unclear, five extra at most",
                   r["status"] == "unclear" and sum(1 for _, k in calls if k == "long") == 2 + 5))
    measure, calls = server(12, {(m, "search"): hold() for m in (8, 5.66)})
    r = search.search(measure, P5, SLO)
    longs = [m for m, k in calls if k == "long"]
    checks.append(("all long levels fail: lighter ones until one holds", r["status"] == "ok"
                   and r["m_limit"] >= 12 and longs[-1] == r["m_limit"] and len(longs) > 2, longs, r["m_limit"]))
    # the light bound is tested once before giving up (a setup that holds at 15.8, just under m_max = 16)
    P16 = dict(P, ratio=1.4, max_extra_long=5, m_max=16)
    measure, calls = server(100, {(16, "search"): hold(), (11.3, "search"): hold()})
    r = search.search(measure, P16, SLO)
    longs = [m for m, k in calls if k == "long"]
    checks.append(("all long levels fail: m_max tested once, then unclear", r["status"] == "unclear"
                   and longs == [11.3, 9.51, 15.8, 16], longs))
    measure, calls = server(16, {(11.3, "search"): hold()})
    r = search.search(measure, P16, SLO)
    checks.append(("a limit at m_max is found", r["status"] == "ok" and r["m_limit"] == 16
                   and r["m_next_heavier"] == 15.8, r["status"], r.get("m_limit")))
    # "not held" is judged by a long level at m_max; if it holds, step 3 goes on from it
    measure, calls = server(100)
    r = search.search(measure, P, SLO)
    checks.append(("never holding: not_held judged by a long level at m_max", r["status"] == "not_held"
                   and calls[-1] == (64, "long") and [m for m, k in calls if k == "long"] == [64], calls[-2:]))
    P22 = dict(P, ratio=1.4, max_extra_long=5, m_max=22.4)
    measure, calls = server(10, {(m, "search"): fail() for m in (2, 4, 8, 16, 22.4)})
    r = search.search(measure, P22, SLO)
    longs = [m for m, k in calls if k == "long"]
    checks.append(("short levels all fail, the long level at m_max holds: step 3 goes on", r["status"] == "ok"
                   and longs == [22.4, 16, 11.4, 8.14] and r["m_limit"] == 11.4 and r["m_next_heavier"] == 8.14,
                   longs, r.get("m_limit")))
    measure, calls = server(5, {(m, "search"): fail() for m in (2, 4, 8, 16, 22.4)})
    r = search.search(measure, P22, SLO)
    longs = [m for m, k in calls if k == "long"]
    checks.append(("after the long level at m_max, still max_extra_long extra long levels", r["status"] == "ok"
                   and longs == [22.4, 16, 11.4, 8.14, 5.81, 4.15] and r["m_limit"] == 5.81, longs, r.get("m_limit")))
    measure, calls = server(0.01, {(m, "search"): fail() for m in (2, 4, 8, 16, 22.4)})
    r = search.search(measure, P22, SLO)
    longs = [m for m, k in calls if k == "long"]
    checks.append(("after the long level at m_max, max_extra_long extra long levels at most, then unclear",
                   r["status"] == "unclear" and longs == [22.4, 16, 11.4, 8.14, 5.81, 4.15], longs))
    # the heavy bound m_min is tested once and never passed by the extra long levels
    measure, calls = server(0.01, {(m, "search"): fail() for m in (0.5, 0.595)})
    r = search.search(measure, dict(P, ratio=1.4, max_extra_long=5), SLO)
    longs = [m for m, k in calls if k == "long"]
    checks.append(("all long levels hold down to m_min: m_min tested once, never passed, then unclear",
                   r["status"] == "unclear" and longs == [0.707, 0.595, 0.425, 0.304, 0.25], longs))
    # levels in conflict (noise near the limit) run once more; the last attempt counts
    first = search.search(server(1.05)[0], P, SLO)
    m_hold, m_fail = first["m_limit"], first["m_next_heavier"]
    measure, calls = server(1.05, {(m_hold, "long"): [fail(), hold()], (m_fail, "long"): [hold(), fail()]})
    r = search.search(measure, P, SLO)
    checks.append(("inversion: the levels in conflict run once more, then ok", r["status"] == "ok"
                   and r["m_limit"] == m_hold and calls.count((m_hold, "long")) == 2
                   and calls.count((m_fail, "long")) == 2, r["status"], r["m_limit"]))
    # the time per token alone can fail a level
    measure, calls = server(0.1, {(0.5, "search"): dict(hold(), over_tpot=26)})
    r = search.search(measure, P, SLO)
    checks.append(("time per token alone fails a level", r["levels"][2]["m"] == 0.5 and r["levels"][2]["holds"] is False))
    checks.append(("round3", [search.round3(x) for x in (1.41421, 0.70711, 12.345, 0.123456)]
                   == [1.41, 0.707, 12.3, 0.123]))
    # MLPerf's early stopping (25 of 4,000, 2 of 1,000, 6 of 1,501; none below 459)
    checks.append(("MLPerf's thresholds", [search.mlperf_max_over(n) for n in (100, 458, 459, 1000, 1501, 4000)]
                   == [-1, -1, 0, 2, 6, 25], [search.mlperf_max_over(n) for n in (100, 458, 459, 1000, 1501, 4000)]))
    checks.append(("search share: 25 of 4,000", [search.max_over(n, "search") for n in (244, 1350, 4000)] == [1, 8, 25]
                   and search.max_over(4000, "long") == 25))
    slo = {"ttft": 450, "tpot": 40}
    lv = {"completed": 4000, "over_ttft": 25, "over_tpot": 25}
    checks.append(("a long level holds at 25 over, fails at 26", search.holds(lv, slo, "long")
                   and not search.holds(dict(lv, over_tpot=26), slo, "long")
                   and not search.holds(dict(lv, over_ttft=26), slo, "long")))
    checks.append(("a search level of 1,000: 6 over allowed, the long rule only 2",
                   search.holds({"completed": 1000, "over_ttft": 0, "over_tpot": 6}, slo, "search")
                   and not search.holds({"completed": 1000, "over_ttft": 0, "over_tpot": 3}, slo, "long")))
    res = {"completed": 4, "ttfts": [0.3, 0.46, 0.1, 0.2],
           "latencies": [0.3 + 0.03 * 9, 0.46 + 0.05, 0.1 + 0.05 * 2, 0.2], "output_lens": [10, 2, 3, 1]}
    try:
        got = search.count_over(res, slo)
    except Exception as e:  # a crash is a failed check
        got = repr(e)
    checks.append(("per-request counts: TTFT over 450 ms, TPOT (latency - ttft) / (tokens - 1) over 40 ms, "
                   "two-token answers in it, one-token answers out", got == {"completed": 4, "over_ttft": 1,
                                                                             "over_tpot": 2}, got))
    # the search judges its own levels by the share (1,000 requests, 4 over: holds), the long ones by MLPerf
    # (4,000 requests, 26 over: fails)
    def share_server(m, kind):
        if kind == "search":
            return {"errors": 0, "client_on_time": True, "completed": 1000, "over_ttft": 0, "over_tpot": 4}
        return {"errors": 0, "client_on_time": True, "completed": 4000, "over_ttft": 0, "over_tpot": 26}
    r = search.search(share_server, P, SLO)
    kinds = {(x["kind"], x["holds"]) for x in r["levels"]}
    checks.append(("search levels judged by the share, long levels by MLPerf", ("search", True) in kinds
                   and ("long", False) in kinds and ("search", False) not in kinds, sorted(kinds)))
    try:
        search.count_over(dict(res, completed=5), slo)
        checks.append(("lists not matching the completed requests: refused", False))
    except ValueError:
        checks.append(("lists not matching the completed requests: refused", True))
    for c in checks:
        print("%-45s %s %s" % (c[0], "ok" if c[1] else "FAILED", " ".join(str(x) for x in c[2:])))
    sys.exit(0 if all(c[1] for c in checks) else 1)


if __name__ == "__main__":
    main()
