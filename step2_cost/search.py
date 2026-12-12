"""serve-ladder step2_cost: the search for a setup's limit, kept apart from Modal so that it can be tested locally
(test_search.py). A level replays the trace at speed m (--timed-trace-sec-multiplier m: the trace's times are
multiplied by m, so a smaller m is a heavier load). A level "holds" by MLPerf's early stopping: for each of the
two limits (time to first token, and time per output token of the requests of more than one output token), the number
of requests over the target is at most the number MLPerf allows its requests (loadgen's early_stopping.cc and
results.cc: percentile 99, confidence 0.99, tolerance 0; 25 of 4,000, 2 of 1,000); a search level allows the same
share as a 4,000-request level (25 of 4,000), since MLPerf's count would leave a short level no room.

A level only counts if it was sent as the trace says. measure() reports it: "errors" (requests that failed) and
"client_on_time" (every request sent with the trace's lengths, and the lag check: p99 <= 10 ms, max <= 100 ms, the
thresholds of check C1). A level with errors stops the search ("errors"); a level the client could not send on time
runs once more (one isolated hiccup does not stop the pass), and late twice in a row it stops the search too
("client_limit"). The search never goes heavier than m_min, the heaviest speed at which the client was
measured on time beforehand against a fake server, so "client_limit" should not happen; it stays as a safety.

The search:
  1. bracket: start at m_start with search levels; while a level holds, halve m (heavier), but never below m_min,
     which is tested once before giving up ("beyond_range": still holding at m_min); while a level fails, double m
     (lighter), never above m_max, which is tested once ("not_held": failing at m_max; m_max then runs as a long
     level, and if it holds, step 3 goes on from it, so that "not_held" is always judged by a long level);
  2. narrow: with a holding m_hold and a failing m_fail (m_fail < m_hold), test their geometric mean, rounded to
     three significant digits, until m_hold / m_fail <= ratio;
  3. confirm with long levels (at least the number of requests set in the settings), first at m_hold, then at m_fail.
     The limit is the heaviest long level that holds, provided every lighter long level tested holds and at least one
     heavier long level was tested and failed ("ok"). Otherwise one more long level, at most max_extra_long of them:
     if no long level holds yet, the lightest one tested times ratio; if the heaviest holding one has no heavier long
     level tested, it divided by ratio; never lighter than m_max nor heavier than m_min, each bound tested once before
     giving up. A lighter long level that fails while a heavier one holds: the levels in
     conflict run once more and the last attempt counts; if the conflict stays, the search ends ("unclear"), as
     it does when the extra levels run out.
When the search ends without a limit after a holding search level ("beyond_range", "client_limit"), the heaviest
holding search level is run again as a long level: if it holds, it is kept as a bound ("m_bound": the setup holds at
least this load), a conservative value.
"""
import math


class Stop(Exception):
    pass


def round3(m):
    """m rounded to three significant digits (the speeds stay readable in file names)."""
    if m <= 0:
        raise ValueError("speed must be positive")
    return round(m, 2 - int(math.floor(math.log10(m))))


SEARCH_SHARE = (25, 4000)  # a search level allows the share over a limit of a 4,000-request long level


def mlperf_max_over(n):
    """MLPerf's early stopping (percentile 99, confidence 0.99, tolerance 0): the most requests over a limit with which
    n requests still pass, the largest t with P(Binomial(n, 0.01) <= t) < 0.01 (-1 if none), on exact integers:
    P(X <= t) < 0.01 when the sum over x <= t of C(n, x) 99^(n - x) is below 100^(n - 1)."""
    limit, total, c, p, t = 100 ** (n - 1), 0, 1, 99 ** n, -1
    for x in range(n + 1):
        total += c * p
        if total >= limit:
            return t
        t = x
        c = c * (n - x) // (x + 1)
        p //= 99
    return t


def max_over(n, kind):
    """The most requests over a limit that a level of n requests may have and still hold."""
    if kind == "long":
        return mlperf_max_over(n)
    return n * SEARCH_SHARE[0] // SEARCH_SHARE[1]


def count_over(result, slo_ms):
    """From the client's detailed result (vllm bench serve --save-detailed): the completed requests and how many exceed
    each limit. Time to first token: ttfts; time per output token of a request: (latency - ttft) / (output tokens - 1),
    for the requests of more than one output token (vLLM's and MLPerf's definition)."""
    ttfts, lats, outs = result["ttfts"], result["latencies"], result["output_lens"]
    if not len(ttfts) == len(lats) == len(outs) == result["completed"]:
        raise ValueError("the client's lists do not match its completed requests")
    tpots = [(lat - ft) / (n - 1) for lat, ft, n in zip(lats, ttfts, outs) if n > 1]
    return {"completed": result["completed"],
            "over_ttft": sum(1 for x in ttfts if x * 1000 > slo_ms["ttft"]),
            "over_tpot": sum(1 for x in tpots if x * 1000 > slo_ms["tpot"])}


def holds(result, slo_ms, kind):
    """Both counts of requests over a limit within what the level's size allows."""
    allowed = max_over(result["completed"], kind)
    return result["over_ttft"] <= allowed and result["over_tpot"] <= allowed


def _level(measure, m, kind, slo_ms, levels):
    """One level. A level whose client was late runs once more (one isolated hiccup does not stop the pass); late
    twice in a row, the client's limit is reached. Every attempt is kept in levels, the late one with holds None."""
    for _attempt in (1, 2):
        r = measure(m, kind)
        r = dict(r, m=m, kind=kind)
        if r["errors"]:
            r["holds"] = None
            levels.append(r)
            raise Stop("errors")
        if r["client_on_time"]:
            r["holds"] = holds(r, slo_ms, kind)
            levels.append(r)
            return r["holds"]
        r["holds"] = None
        levels.append(r)
    raise Stop("client_limit")


def search(measure, p, slo_ms):
    """measure(m, kind) runs one level at speed m (kind "search" or "long") and returns a dict with errors,
    client_on_time, completed, over_ttft and over_tpot (count_over; anything else is kept). p holds m_start, m_min,
    m_max, ratio and max_extra_long. Returns the outcome and the levels in the order they ran."""
    levels = []
    try:
        out = _search(measure, p, slo_ms, levels)
    except Stop as e:
        out = {"status": str(e), "m_limit": None}
    if out["status"] in ("beyond_range", "client_limit"):
        held = [r["m"] for r in levels if r["kind"] == "search" and r["holds"]]
        out["m_bound"] = None
        if held:
            try:
                if _level(measure, min(held), "long", slo_ms, levels):
                    out["m_bound"] = min(held)
            except Stop as e:
                out["bound_stop"] = str(e)
    return dict(out, levels=levels)


def _search(measure, p, slo_ms, levels):
    # 1. bracket
    m_hold = m_fail = None
    m = p["m_start"]
    if _level(measure, m, "search", slo_ms, levels):
        m_hold = m
        while m_fail is None:
            nxt = round3(m_hold / 2)
            if nxt < p["m_min"]:
                if m_hold <= p["m_min"]:
                    return {"status": "beyond_range", "m_limit": None}
                nxt = p["m_min"]
            if _level(measure, nxt, "search", slo_ms, levels):
                m_hold = nxt
            else:
                m_fail = nxt
    else:
        m_fail = m
        while m_hold is None:
            nxt = round3(m_fail * 2)
            if nxt > p["m_max"]:
                if m_fail >= p["m_max"]:
                    # "not held" is judged by a long level: m_max runs as one; if it holds, step 3 goes on from it
                    if not _level(measure, p["m_max"], "long", slo_ms, levels):
                        return {"status": "not_held", "m_limit": None}
                    return _confirm(measure, p, slo_ms, levels, {p["m_max"]: True})
                nxt = p["m_max"]
            if _level(measure, nxt, "search", slo_ms, levels):
                m_hold = nxt
            else:
                m_fail = nxt

    # 2. narrow
    while m_hold / m_fail > p["ratio"]:
        mid = round3(math.sqrt(m_hold * m_fail))
        if mid in (m_hold, m_fail):
            break  # the rounding can no longer split the interval
        if _level(measure, mid, "search", slo_ms, levels):
            m_hold = mid
        else:
            m_fail = mid

    # 3. confirm with long levels
    tested = {}
    for m in (m_hold, m_fail):
        tested[m] = _level(measure, m, "long", slo_ms, levels)
    return _confirm(measure, p, slo_ms, levels, tested)


def _confirm(measure, p, slo_ms, levels, tested):
    """Step 3 from the long levels already run ({m: holds}): the levels in conflict run once more, and extra long
    levels until a limit, at most max_extra_long of them."""
    extra = 0
    rerun = False
    while True:
        held = sorted(m for m, h in tested.items() if h)
        if held:
            m_h = held[0]  # the heaviest long level that holds
            lighter_failed = [m for m, h in tested.items() if m > m_h and not h]
            if lighter_failed:
                if rerun:
                    return {"status": "unclear", "m_limit": None}
                rerun = True  # noise near the limit; the levels in conflict run once more, the last attempt counts
                for m in sorted([m_h] + lighter_failed):
                    tested[m] = _level(measure, m, "long", slo_ms, levels)
                continue
            heavier = [m for m in tested if m < m_h]
            if heavier:
                return {"status": "ok", "m_limit": m_h, "m_next_heavier": max(heavier)}
            nxt = round3(m_h / p["ratio"])
        else:
            nxt = round3(max(tested) * p["ratio"])
        nxt = min(max(nxt, p["m_min"]), p["m_max"])  # a bound is tested once before giving up, as in the bracket
        if extra >= p["max_extra_long"] or nxt in tested:
            return {"status": "unclear", "m_limit": None}
        extra += 1
        tested[nxt] = _level(measure, nxt, "long", slo_ms, levels)
