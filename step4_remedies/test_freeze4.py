"""serve-ladder step4_remedies: the tests of freeze4.py (the freeze rule), on fabricated levels.

Usage: PYTHONDONTWRITEBYTECODE=1 python3 -I -B test_freeze4.py <empty scratch folder>
Prints one line per check ("ok" or "FAILED"), then one line per planted defect ("seen" or "MISSED"); exit code 0
when every check holds and every planted defect is seen. The scratch folder keeps the fabricated files.

The fabricated cases, each with the verdict it must give:
a fabricated freeze is recognised; a long first token (overload, chunked reading, transfer) without a silence is
not; a silence of 300 ms with no other program touched gives ENGINE_ONLY_STOP; a catch-up or a late send without a
silence gives nothing; the edges of the three thresholds (299 and 300 ms, 7 and 8 tokens, 14.9 and 15 ms); with MTP,
a response at four tokens per chunk without a stop is not a catch-up. Then what each sign reads, the launcher's
`_lags`, the levels that cannot be read, the file functions and the command line, and that no generated text is
kept or printed.

Planted defects: each one is a change of freeze4.py's text, loaded as a module; the same checks must then fail.
(A second freeze at the rerun stopping the block is the block loop's test, not this module's.)
"""
import ast
import contextlib
import copy
import io
import json
import math
import os
import sys
import types

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import freeze4  # noqa: E402

LAUNCHER = os.path.join(HERE, "..", "step2_cost", "modal_cost.py")
M = 8  # the speed of the fabricated levels: a power of two, so that their schedule is exact in floating point
SENTINEL = "A-GENERATED-TEXT-THAT-MUST-NEVER-BE-KEPT-NOR-PRINTED"
MAIN_GUARD = ast.parse('__name__ == "__main__"').body[0].value


def trace_of(n):
    """n trace times: two requests at 0 s (the second one can be late by an exact number of ms), then one every
    125 ms (one second apart at speed 8)."""
    return [0.0, 0.0] + [k / 8 for k in range(1, n - 1)]


def fabricated(n=40, silences=None, extra=None, late=None, first_tokens=None, per_chunk=1, chunks=20, base=0.0,
               m=M, times=None):
    """A level's file as a dict, and its trace times. Every request is sent on time, waits 80 ms for its first
    token, then receives `chunks` chunks of `per_chunk` tokens 6 ms apart, except:
    silences {request: [ms, ...]}: these gaps replace the first gaps of the response;
    extra {request: tokens}: tokens more than `per_chunk` per chunk; late {request: ms}: the lag of its send;
    first_tokens {request: ms}: its wait for the first token. With base 0 the lags are exact. `times`: other
    trace times than trace_of(n)."""
    silences, extra, late, first_tokens = silences or {}, extra or {}, late or {}, first_tokens or {}
    times = trace_of(n) if times is None else times
    level = {"start_times": [], "ttfts": [], "itls": [], "output_lens": [], "generated_texts": [], "errors": []}
    for i, t in enumerate(times):
        gaps = [0.006] * (chunks - 1)
        for k, ms in enumerate(silences.get(i, [])):
            gaps[k] = ms / 1000
        level["start_times"].append(base + t * m + late.get(i, 0.0) / 1000)
        level["ttfts"].append(first_tokens.get(i, 80.0) / 1000)
        level["itls"].append(gaps)
        level["output_lens"].append(per_chunk * chunks + extra.get(i, 0))
        level["generated_texts"].append(SENTINEL)
        level["errors"].append("")
    return level, times


def signs(g, level_and_times, m=M, per_chunk=1):
    """g.signs() of a fabricated level; a crash is returned as a failed result, never raised."""
    level, times = level_and_times
    try:
        return g.signs(level, times, m, per_chunk)
    except Exception as e:  # noqa: BLE001
        return {"crash": "%s: %s" % (type(e).__name__, e)}


def refused(g, why, level, times, m=M, per_chunk=1):
    """True when g.signs() refuses the level with a ValueError that says `why`."""
    try:
        g.signs(level, times, m, per_chunk)
    except ValueError as e:
        return why in str(e)
    except Exception:  # noqa: BLE001
        return False
    return False


def launcher_lags():
    """step2_cost/modal_cost.py `_lags`, taken out of its file as a syntax tree (the file needs Modal)."""
    with open(LAUNCHER, encoding="utf-8") as f:
        tree = ast.parse(f.read())
    keep = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_lags"]
    space = {}
    exec(compile(ast.Module(body=keep, type_ignores=[]), LAUNCHER, "exec"), space)
    return space["_lags"]


def no_effect_at_import(path):
    """The module's own code is a docstring, imports, constants, functions and the __main__ guard, nothing else."""
    with open(path, encoding="utf-8") as f:
        tree = ast.parse(f.read())
    odd = []
    for k, node in enumerate(tree.body):
        if k == 0 and isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant):
            continue
        if isinstance(node, (ast.Import, ast.ImportFrom, ast.FunctionDef)):
            continue
        if isinstance(node, ast.Assign) and all(isinstance(t, ast.Name) for t in node.targets) \
                and not any(isinstance(x, ast.Call) for x in ast.walk(node.value)):
            continue
        if isinstance(node, ast.If) and ast.dump(node.test) == ast.dump(MAIN_GUARD):
            continue
        odd.append(type(node).__name__)
    return odd


def write_run(folder, blocks):
    """A fabricated run: {block: [(level name, kind, m, level dict or None for no file or a text for a broken
    file)]}, each block with its summary.json."""
    for block, levels in blocks.items():
        os.makedirs(os.path.join(folder, block), exist_ok=True)
        entries = []
        for name, kind, m, level in levels:
            entries.append({"name": name, "kind": kind, "sec_multiplier": m})
            if level is not None:
                with open(os.path.join(folder, block, name + ".json"), "w") as f:
                    f.write(level if isinstance(level, str) else json.dumps(level))
        if block != "block_09_without_summary":
            with open(os.path.join(folder, block, "summary.json"), "w") as f:
                json.dump({"steps": {"levels": entries}}, f)


def command(g, argv):
    """g.main(argv): (exit code, what it printed); a crash is a failed result."""
    out = io.StringIO()
    try:
        with contextlib.redirect_stdout(out):
            rc = g.main(argv)
    except Exception as e:  # noqa: BLE001
        return "crash: %s" % type(e).__name__, out.getvalue()
    return rc, out.getvalue()


def suite(g, scratch):
    """Every check on the module g (freeze4, or freeze4 with a planted defect): [(name, ok, details)]."""
    checks = []

    def check(name, ok, *details):
        checks.append((name, bool(ok)) + details)

    # 1. a fabricated freeze: silences on several responses, 33 catch-ups, a late send
    r = signs(g, fabricated(n=60, silences={5: [1450.0], 6: [1450.0, 310.0], 9: [320.0]},
                            extra={k: 12 for k in range(20, 53)}, late={1: 111.6, 30: 43.0}))
    check("a fabricated freeze is recognised: FREEZE", r.get("verdict") == "FREEZE", r)
    check("the freeze's signs: C 1450 ms, 4 silences, E 33, F 111.6 ms",
          r.get("C_ms") == 1450.0 and r.get("silences_300") == 4 and r.get("E") == 33
          and abs(r.get("F_ms", 0) - 111.6) < 1e-9 and r.get("requests") == 60, r)
    r = signs(g, fabricated(silences={3: [500.0]}, extra={7: 8}))
    check("a silence and a catch-up, the client on time: FREEZE", r.get("verdict") == "FREEZE" and r.get("E") == 1
          and r.get("F_ms") == 0.0, r)
    r = signs(g, fabricated(silences={3: [500.0]}, late={1: 15.0}))
    check("a silence and a late send, no catch-up: FREEZE", r.get("verdict") == "FREEZE" and r.get("E") == 0
          and r.get("F_ms") == 15.0, r)

    # 2. a long first token is not a silence: overload, chunked reading, transfer
    slow = {"overload: every first token 600 to 1,600 ms": {i: 600.0 + 25 * i for i in range(40)},
            "chunked reading: ten first tokens of 2,500 ms": {i: 2500.0 for i in range(5, 15)},
            "transfer: every first token 480 ms": {i: 480.0 for i in range(40)}}
    for name, first in slow.items():
        r = signs(g, fabricated(first_tokens=first))
        check("a long first token is not a stop (%s)" % name, "verdict" in r and r["verdict"] is None
              and r.get("C_ms") == 6.0 and r.get("silences_300") == 0, r)
    r = signs(g, fabricated(first_tokens={i: 1600.0 for i in range(40)}, extra={7: 30}, late={1: 111.6}))
    check("long first tokens, a catch-up and a late send, no silence: nothing", "verdict" in r
          and r["verdict"] is None and r.get("E") == 1, r)

    # 3. a silence of 300 ms and no other program touched: a stop of the engine alone
    r = signs(g, fabricated(silences={3: [300.0]}))
    check("a silence of 300 ms alone: ENGINE_ONLY_STOP", r.get("verdict") == "ENGINE_ONLY_STOP"
          and r.get("C_ms") == 300.0 and r.get("silences_300") == 1 and r.get("E") == 0 and r.get("F_ms") == 0.0, r)
    r = signs(g, fabricated(silences={3: [23308.0, 400.0], 4: [23308.0]}, extra={7: 7}, late={1: 4.2}))
    check("an attach of nsys (23 s of silence, nothing else): ENGINE_ONLY_STOP",
          r.get("verdict") == "ENGINE_ONLY_STOP" and r.get("silences_300") == 3, r)

    # 4. a catch-up or a late send without a silence of 300 ms: nothing
    r = signs(g, fabricated(extra={7: 8, 8: 40}))
    check("catch-ups without a silence: nothing", "verdict" in r and r["verdict"] is None and r.get("E") == 2, r)
    r = signs(g, fabricated(late={1: 28.1, 12: 16.5}))
    check("late sends without a silence: nothing", "verdict" in r and r["verdict"] is None
          and abs(r.get("F_ms", 0) - 28.1) < 1e-9, r)
    r = signs(g, fabricated(silences={3: [299.0]}, extra={7: 8}, late={1: 111.6}))
    check("a catch-up and a late send with a silence of 299 ms: nothing", "verdict" in r and r["verdict"] is None
          and r.get("C_ms") == 299.0 and r.get("silences_300") == 0, r)

    # 5. the edges of the three thresholds
    r = signs(g, fabricated(silences={3: [300.0]}, extra={7: 8}, late={1: 111.6}))
    check("edge of C: 300 ms with the other signs is a freeze", r.get("verdict") == "FREEZE"
          and r.get("silences_300") == 1, r)
    below = math.nextafter(0.3, 0.0) * 1000
    r = signs(g, fabricated(silences={3: [below], 4: [299.0]}, extra={7: 8}, late={1: 111.6}))
    check("edge of C: the number just under 300 ms is not a stop", "verdict" in r and r["verdict"] is None
          and r.get("silences_300") == 0 and r.get("C_ms") == below, r)
    r = signs(g, fabricated(silences={3: [500.0]}, extra={7: 7, 8: 7}))
    check("edge of E: 7 tokens more than chunks is not a catch-up", r.get("verdict") == "ENGINE_ONLY_STOP"
          and r.get("E") == 0, r)
    r = signs(g, fabricated(silences={3: [500.0]}, extra={7: 7, 8: 8}))
    check("edge of E: 8 tokens more than chunks is a catch-up", r.get("verdict") == "FREEZE" and r.get("E") == 1, r)
    r = signs(g, fabricated(silences={3: [500.0]}, late={1: 14.9}))
    check("edge of F: a send 14.9 ms late is not late", r.get("verdict") == "ENGINE_ONLY_STOP"
          and abs(r.get("F_ms", 0) - 14.9) < 1e-9, r)
    r = signs(g, fabricated(silences={3: [500.0]}, late={1: math.nextafter(0.015, 0.0) * 1000}))
    check("edge of F: the number just under 15 ms is not late", r.get("verdict") == "ENGINE_ONLY_STOP"
          and 14.99 < r.get("F_ms", 0) < 15.0, r)
    r = signs(g, fabricated(silences={3: [500.0]}, late={1: 15.0}))
    check("edge of F: a send 15 ms late is late", r.get("verdict") == "FREEZE" and r.get("F_ms") == 15.0, r)

    # 6. MTP: a chunk carries up to four tokens
    mtp = fabricated(per_chunk=4)
    r = signs(g, mtp, per_chunk=4)
    check("MTP: four tokens per chunk without a stop is not a catch-up", "verdict" in r and r["verdict"] is None
          and r.get("E") == 0 and r.get("tokens_per_chunk_max") == 4, r)
    r = signs(g, fabricated(per_chunk=4, silences={3: [500.0]}), per_chunk=4)
    check("MTP: four tokens per chunk and a silence: ENGINE_ONLY_STOP", r.get("verdict") == "ENGINE_ONLY_STOP"
          and r.get("E") == 0, r)
    r = signs(g, fabricated(per_chunk=4, silences={3: [500.0]}), per_chunk=1)
    check("the same level read without MTP's chunk size: 40 catch-ups, FREEZE (the size is used)",
          r.get("verdict") == "FREEZE" and r.get("E") == 40 and r.get("tokens_per_chunk_max") == 1, r)
    r = signs(g, fabricated(per_chunk=4, silences={3: [500.0]}, extra={7: 7}), per_chunk=4)
    check("MTP, edge of E: 7 tokens more than four per chunk is not a catch-up",
          r.get("verdict") == "ENGINE_ONLY_STOP" and r.get("E") == 0, r)
    r = signs(g, fabricated(per_chunk=4, silences={3: [500.0]}, extra={7: 8}), per_chunk=4)
    check("MTP, edge of E: 8 tokens more than four per chunk is a catch-up", r.get("verdict") == "FREEZE"
          and r.get("E") == 1, r)

    # 7. what each sign reads
    r = signs(g, fabricated(silences={0: [310.0], 20: [900.0, 305.0], 39: [450.0]}))
    check("C is the longest silence of all the responses, and every silence is counted",
          r.get("C_ms") == 900.0 and r.get("silences_300") == 4, r)
    r = signs(g, fabricated(silences={39: [0.006] * 18 + [700.0]}))
    check("the last gap of the last response is read", r.get("C_ms") == 700.0 and r.get("silences_300") == 1, r)
    r = signs(g, fabricated(silences={3: [500.0]}, extra={7: 100}))
    check("E counts responses, not tokens", r.get("E") == 1, r)
    r = signs(g, fabricated(silences={3: [500.0]}, late={39: 20.0}))
    check("the send of the last request is read", r.get("verdict") == "FREEZE" and abs(r.get("F_ms", 0) - 20.0) < 1e-6,
          r)
    r = signs(g, fabricated(silences={3: [500.0]}, late={i: -30.0 for i in range(1, 40)}))
    check("sends ahead of the schedule are not late", r.get("verdict") == "ENGINE_ONLY_STOP"
          and r.get("F_ms") == 0.0, r)
    r = signs(g, fabricated(silences={3: [500.0]}, late={12: 40.0}, base=734.25))
    check("the lags are counted from the first send (a clock that starts at 734 s)", r.get("verdict") == "FREEZE"
          and abs(r.get("F_ms", 0) - 40.0) < 1e-6, r)
    r = signs(g, fabricated(silences={3: [500.0]}, late={i: 500.0 for i in range(40)}))
    check("every send late by the same time, the first one too: no lag", r.get("verdict") == "ENGINE_ONLY_STOP"
          and abs(r.get("F_ms", 1)) < 1e-9, r)
    r = signs(g, fabricated(silences={3: [500.0]}, late={12: 40.0}, m=7.92), m=7.92)
    check("the schedule follows the level's speed (m = 7.92)", r.get("verdict") == "FREEZE"
          and abs(r.get("F_ms", 0) - 40.0) < 1e-6, r)
    level, times = fabricated(silences={3: [500.0]}, m=7.92)
    r = signs(g, (level, times), m=4)
    check("the same sends read at another speed are late", r.get("verdict") == "FREEZE"
          and abs(r.get("F_ms", 0) - (7.92 - 4) * times[-1] * 1000) < 1e-6, r)
    level, times = fabricated(silences={3: [500.0]}, late={12: 40.0})
    r = signs(g, (level, [t + 5.0 for t in times]))
    check("the schedule is counted from the trace's first time (a trace that starts at 5 s)",
          r.get("verdict") == "FREEZE" and r.get("F_ms") == signs(g, (level, times)).get("F_ms")
          and abs(r.get("F_ms", 0) - 40.0) < 1e-6, r)
    r = signs(g, fabricated(silences={3: [500.0]}, late={12: 40.0}, times=[0.5 + k / 8 for k in range(40)]))
    check("the schedule is counted from the first request, not the second (two first requests apart)",
          r.get("verdict") == "FREEZE" and abs(r.get("F_ms", 0) - 40.0) < 1e-6, r)
    r = signs(g, fabricated(silences={3: [500.0]}, late={12: 40.0}, m=0.5), m=0.5)
    check("a speed under 1 is a speed (m = 0.5)", r.get("verdict") == "FREEZE" and abs(r.get("F_ms", 0) - 40.0) < 1e-6, r)
    r = signs(g, fabricated(chunks=1, extra={7: 8}, late={1: 111.6}))
    check("responses of one chunk have no silence: C is 0, nothing", "verdict" in r and r["verdict"] is None
          and r.get("C_ms") == 0.0 and r.get("silences_300") == 0 and r.get("E") == 1, r)
    level, times = fabricated(per_chunk=4, silences={3: [500.0]})
    try:
        r = g.signs(level, times, M)
    except Exception as e:  # noqa: BLE001
        r = {"crash": "%s: %s" % (type(e).__name__, e)}
    check("without a chunk size given, a chunk carries one token",
          r.get("tokens_per_chunk_max") == 1 and r.get("E") == 40 and r.get("verdict") == "FREEZE", r)
    level, times = fabricated(n=50, late={i: (i * 37 % 11) - 3.0 for i in range(1, 50)}, base=100.5, m=7.92)
    try:
        theirs = launcher_lags()(level, [{"timestamp": t} for t in times], 50, 7.92)
        mine = sorted(g.send_lags(level["start_times"], times, 7.92))
        r = signs(g, (level, times), m=7.92)
        same = mine == theirs and r.get("F_ms") == theirs[-1]
    except Exception as e:  # noqa: BLE001
        same, r = False, "crash: %s" % type(e).__name__
    check("the lags are those of the launcher's _lags (modal_cost.py), F its last one", same, r)
    level, times = fabricated(silences={3: [500.0]}, extra={7: 8}, late={1: 20.0})
    before = copy.deepcopy((level, times))
    r = signs(g, (level, times))
    check("signs() changes neither the level nor the trace", (level, times) == before, r)
    check("signs() returns the raw values under their names, and no text",
          sorted(r) == ["C_ms", "E", "F_ms", "requests", "silences_300", "tokens_per_chunk_max", "verdict"]
          and type(r["C_ms"]) is float and type(r["F_ms"]) is float and type(r["E"]) is int
          and type(r["silences_300"]) is int and SENTINEL not in json.dumps(r), sorted(r))
    try:
        line = g.describe(signs(g, fabricated(silences={3: [1450.0]}, extra={7: 8}, late={1: 111.6})))
        calm = g.describe(signs(g, fabricated()))
    except Exception as e:  # noqa: BLE001
        line = calm = "crash: %s" % type(e).__name__
    check("describe(): one line with C, E, F and the verdict",
          line == "C 1450 ms (1 silences >= 300 ms), E 1, F 111.6 ms: FREEZE"
          and calm == "C 6 ms (0 silences >= 300 ms), E 0, F 0.0 ms: no stop", line, calm)

    # 8. a level that cannot be read is refused, never passed for a level without a freeze
    level, times = fabricated(silences={3: [500.0]}, extra={7: 8})
    for key in ("start_times", "itls", "output_lens"):
        check("refused: no list %s" % key, refused(g, "no list %s" % key, {k: v for k, v in level.items() if k != key},
                                                   times))
        check("refused: %s is not a list" % key, refused(g, "no list %s" % key, dict(level, **{key: None}), times))
        check("refused: %s one entry short" % key, refused(g, "one entry per request",
                                                           dict(level, **{key: level[key][:-1]}), times))
    check("refused: an empty level file", refused(g, "no list start_times, itls, output_lens", {}, times))
    check("refused: no level", refused(g, "not a dict", None, times))
    check("refused: a level without a request", refused(g, "no request",
                                                        {"start_times": [], "itls": [], "output_lens": []}, times))
    check("refused: fewer trace times than requests", refused(g, "39 times for 40 requests", level, times[:-1]))
    check("refused: no trace", refused(g, "0 times for 40 requests", level, []))
    check("refused: the trace as the launcher's dicts", refused(g, "not a number", level,
                                                               [{"timestamp": t} for t in times]))
    check("refused: a gap that is not a number", refused(g, "not a number",
                                                         dict(level, itls=[[None]] + level["itls"][1:]), times))
    check("refused: a response without its list of gaps", refused(g, "not a number",
                                                                 dict(level, itls=[None] + level["itls"][1:]), times))
    check("refused: a start time that is not a number",
          refused(g, "not a number", dict(level, start_times=level["start_times"][:-1] + ["x"]), times))
    for bad in (0, -7.92, None, "7.92", True, float("nan")):
        check("refused: the speed %r" % (bad,), refused(g, "speed m", level, times, m=bad))
    for bad in (0, -1, 1.5, 4.0, "4", None, True):
        check("refused: %r tokens per chunk" % (bad,), refused(g, "tokens_per_chunk_max", level, times, per_chunk=bad))
    r = signs(g, (level, times + [99.0, 100.0]))
    check("more trace times than requests: read (the level's requests are the first of the trace)",
          r.get("verdict") == "FREEZE" and r.get("requests") == 40, r)

    # 9. the module: no effect at import, its thresholds as named constants
    check("freeze4.py has no effect at import", no_effect_at_import(os.path.join(HERE, "freeze4.py")) == [],
          no_effect_at_import(os.path.join(HERE, "freeze4.py")))
    check("the thresholds are named constants", all(hasattr(g, k) for k in (
        "SILENCE_MS", "CATCHUP_TOKENS", "CATCHUP_RESPONSES", "SEND_LAG_MS", "FREEZE", "ENGINE_ALONE")))

    # 10. the file functions and the command line, on a fabricated run
    runs = os.path.join(scratch, "runs")
    frozen, times = fabricated(n=60, silences={5: [1450.0]}, extra={k: 12 for k in range(20, 53)}, late={1: 111.6})
    nsys, _ = fabricated(n=60, silences={5: [21231.0]})
    calm, _ = fabricated(n=60)
    mtp, _ = fabricated(n=60, per_chunk=4, silences={5: [500.0]})
    write_run(os.path.join(runs, "run_a"), {
        "block_00_setup": [("fingerprint_01_m4", "fingerprint", M, calm), ("level_02_m8", "long", M, frozen),
                           ("level_03_m8", "long", M, calm)],
        "block_01_setup-nsys": [("warmup_01_m4", "warmup", M, calm), ("level_02_m8", "fixed", M, nsys)],
        "block_09_without_summary": [("level_02_m8", "long", M, frozen)],
        "not_a_block": [("level_02_m8", "long", M, frozen)]})
    write_run(os.path.join(runs, "run_b"), {
        "block_00_setup": [("warmup_01_m4", "warmup", M, calm), ("level_02_m8", "long", M, None),
                           ("level_03_m8", "long", M, "{\"start_times\": [1.0"),
                           ("level_04_m8", "long", M, {"start_times": [0.0], "itls": [[0.5]]}),
                           ("level_05_m8", "long", None, calm), ("level_06_m8", "long", M, "[1, 2]")]})
    write_run(os.path.join(runs, "run_mtp"), {"block_00_mtp": [("level_02_m8", "long", M, mtp)]})
    trace_path = os.path.join(scratch, "trace.jsonl")
    with open(trace_path, "w") as f:
        for t in times:
            f.write(json.dumps({"timestamp": t, "input_length": 100, "output_length": 20, "hash_ids": [1, 2]}) + "\n")
        f.write("\n")
    frozen_path = os.path.join(runs, "run_a", "block_00_setup", "level_02_m8.json")
    try:
        read = g.read_level(frozen_path)
        got_times = g.read_trace_times(trace_path)
        of_files = g.signs_of_files(frozen_path, trace_path, M)
        listed = [(b, e["name"], p is not None) for b, e, p in g.levels_of_run(os.path.join(runs, "run_a"))]
        listed_b = [(e["name"], p is not None) for b, e, p in g.levels_of_run(os.path.join(runs, "run_b"))]
    except Exception as e:  # noqa: BLE001
        read, got_times, of_files, listed, listed_b = {"crash": type(e).__name__}, None, None, None, None
    check("read_level() keeps the three lists the rule reads, and no generated text",
          sorted(read) == ["itls", "output_lens", "start_times"] and SENTINEL not in json.dumps(read), sorted(read))
    check("read_trace_times(): the times of the file, in its order, a blank line passed", got_times == times)
    check("signs_of_files(): the signs of the file", of_files == signs(g, (frozen, times))
          and (of_files or {}).get("verdict") == "FREEZE", of_files)
    check("levels_of_run(): the levels of the blocks with a summary, in order", listed == [
        ("block_00_setup", "fingerprint_01_m4", True), ("block_00_setup", "level_02_m8", True),
        ("block_00_setup", "level_03_m8", True), ("block_01_setup-nsys", "warmup_01_m4", True),
        ("block_01_setup-nsys", "level_02_m8", True)], listed)
    check("levels_of_run(): a level that left no file is listed without a path",
          listed_b is not None and listed_b[:2] == [("warmup_01_m4", True), ("level_02_m8", False)], listed_b)
    real_listdir = os.listdir
    os.listdir = lambda path: sorted(real_listdir(path), reverse=True)  # a folder that lists its blocks backwards
    try:
        backwards = [(b, e["name"]) for b, e, p in g.levels_of_run(os.path.join(runs, "run_a"))]
    except Exception as e:  # noqa: BLE001
        backwards = "crash: %s" % type(e).__name__
    finally:
        os.listdir = real_listdir
    check("levels_of_run(): the blocks in the order of their names, whatever the folder's order",
          backwards == [(b, n) for b, n, _ in (listed or [])] and len(backwards) == 5, backwards)
    rc, out = command(g, [runs, trace_path, "run_a"])
    lines = out.split("\n")
    check("command line: one line per level, exit code 0", rc == 0 and len(lines) == 9
          and lines[0].startswith("run | block | level | kind | m | requests | C longest silence (ms)"), rc, len(lines))
    check("command line: the frozen level's line",
          "run_a | block_00_setup | level_02_m8 | long | 8 | 60 | 1450 | 1 | 33 | 111.6 | FREEZE" in lines, lines[2:3])
    check("command line: the level under nsys is a stop of the engine alone",
          "run_a | block_01_setup-nsys | level_02_m8 | fixed | 8 | 60 | 21231 | 1 | 0 | 0.0 | ENGINE_ONLY_STOP"
          in lines, lines[5:6])
    check("command line: a calm level has no verdict",
          "run_a | block_00_setup | level_03_m8 | long | 8 | 60 | 6 | 0 | 0 | 0.0 | -" in lines, lines[3:4])
    check("command line: the last line counts the levels and the stops",
          "levels read: 5; with a stop (a silence >= 300 ms): 2; not read: 0" in lines, lines[-2:])
    check("command line: no generated text is printed", SENTINEL not in out and "generated" not in out)
    rc, out = command(g, [runs, trace_path, "run_a", "run_b"])
    lines = out.split("\n")
    check("command line: levels that cannot be read are written, exit code 1", rc == 1
          and "levels read: 6; with a stop (a silence >= 300 ms): 2; not read: 5" in lines, rc, lines[-2:])
    wanted = ["run_b | block_00_setup | level_02_m8 | long | 8 | not read: the level left no file",
              "run_b | block_00_setup | level_04_m8 | long | 8 | not read: the level has no list output_lens",
              "run_b | block_00_setup | level_05_m8 | long | None | not read: the speed m must be a positive number: "
              "None",
              "run_b | block_00_setup | level_06_m8 | long | 8 | not read: the level's file does not hold a JSON "
              "object"]
    check("command line: why each level was not read", all(w in lines for w in wanted)
          and any(l.startswith("run_b | block_00_setup | level_03_m8 | long | 8 | not read: ") for l in lines),
          [l for l in lines if "not read" in l])
    rc, out = command(g, [runs, trace_path, "run_mtp", "--tokens-per-chunk-max", "4"])
    check("command line: --tokens-per-chunk-max 4 reads MTP's chunks", rc == 0
          and "run_mtp | block_00_mtp | level_02_m8 | long | 8 | 60 | 500 | 1 | 0 | 0.0 | ENGINE_ONLY_STOP" in out,
          out)
    rc, out = command(g, [runs, trace_path, "--tokens-per-chunk-max", "4", "run_mtp"])
    check("command line: the option can come before the runs", rc == 0
          and "run_mtp | block_00_mtp | level_02_m8 | long | 8 | 60 | 500 | 1 | 0 | 0.0 | ENGINE_ONLY_STOP" in out,
          out)
    rc, out = command(g, [runs, trace_path, "run_mtp"])
    check("command line: without the option the same level reads as a freeze", rc == 0
          and "run_mtp | block_00_mtp | level_02_m8 | long | 8 | 60 | 500 | 1 | 60 | 0.0 | FREEZE" in out, out)
    rc, out = command(g, [runs, trace_path, "run_mtp", "--tokens-per-chunk-max", "1"])
    check("command line: --tokens-per-chunk-max 1 is the same as no option", rc == 0
          and "run_mtp | block_00_mtp | level_02_m8 | long | 8 | 60 | 500 | 1 | 60 | 0.0 | FREEZE" in out, out)
    option = "--tokens-per-chunk-max"
    for name, argv, said in (
            ("no argument", [], "usage: "), ("no run", [runs, trace_path], "usage: "),
            ("the option without its number", [runs, trace_path, "run_a", option], option + " takes "),
            ("0 tokens per chunk", [runs, trace_path, "run_a", option, "0"], option + " takes "),
            ("x tokens per chunk", [runs, trace_path, "run_a", option, "x"], option + " takes "),
            ("a run that does not exist", [runs, trace_path, "run_a", "run_missing"],
             "not found: %s\n" % os.path.join(runs, "run_missing")),
            ("a first run that does not exist", [runs, trace_path, "run_missing", "run_a"],
             "not found: %s\n" % os.path.join(runs, "run_missing")),
            ("a trace that does not exist", [runs, trace_path + ".missing", "run_a"],
             "not found: %s\n" % (trace_path + ".missing"))):
        rc, out = command(g, argv)
        check("command line: refused with exit code 2, and why: %s" % name,
              rc == 2 and out.startswith(said) and out.count("\n") == 1, rc, out)
    return checks


# each one: (what the defect is, the text of freeze4.py to change, its replacement)
PLANTS = [
    ("a stop from 299 ms", "SILENCE_MS = 300.0", "SILENCE_MS = 299.0"),
    ("a stop from 301 ms only", "SILENCE_MS = 300.0", "SILENCE_MS = 301.0"),
    ("300 ms exactly is not a stop", "        stop = longest >= SILENCE_MS", "        stop = longest > SILENCE_MS"),
    ("300 ms exactly is not counted as a silence", "                if ms >= SILENCE_MS:",
     "                if ms > SILENCE_MS:"),
    ("the silences in seconds", "                ms = gap * 1000", "                ms = gap"),
    ("C is the last gap, not the longest", "                if ms > longest:\n                    longest = ms\n",
     "                longest = ms\n"),
    ("only the first gap of a response is read", "            for gap in response:",
     "            for gap in response[:1]:"),
    ("the last response is not read", "        for response in gaps:", "        for response in gaps[:-1]:"),
    ("the first token is read as a silence", "        for response in gaps:",
     "        for response in [[t] + list(x) for t, x in zip(level[\"ttfts\"], gaps)]:"),
    ("a catch-up from 7 tokens", "CATCHUP_TOKENS = 8", "CATCHUP_TOKENS = 7"),
    ("a catch-up from 9 tokens", "CATCHUP_TOKENS = 8", "CATCHUP_TOKENS = 9"),
    ("8 tokens exactly is not a catch-up", "(len(response) + 1) >= CATCHUP_TOKENS",
     "(len(response) + 1) > CATCHUP_TOKENS"),
    ("the first chunk is not counted", "tokens_per_chunk_max * (len(response) + 1)",
     "tokens_per_chunk_max * len(response)"),
    ("MTP's chunk size is not used", "tokens - tokens_per_chunk_max * (len(response) + 1)",
     "tokens - (len(response) + 1)"),
    ("E counts tokens, not responses", "        catchups = sum(1 for response, tokens in zip(gaps, lens)",
     "        catchups = sum(tokens - tokens_per_chunk_max * (len(response) + 1) for response, tokens in "
     "zip(gaps, lens)"),
    ("two catch-ups are needed", "CATCHUP_RESPONSES = 1", "CATCHUP_RESPONSES = 2"),
    ("no catch-up is needed", "CATCHUP_RESPONSES = 1", "CATCHUP_RESPONSES = 0"),
    ("the client late from 14.9 ms", "SEND_LAG_MS = 15.0", "SEND_LAG_MS = 14.9"),
    ("the client late from 15.1 ms only", "SEND_LAG_MS = 15.0", "SEND_LAG_MS = 15.1"),
    ("15 ms exactly is not late", "lag >= SEND_LAG_MS", "lag > SEND_LAG_MS"),
    ("a freeze needs both signs", "catchups >= CATCHUP_RESPONSES or lag >= SEND_LAG_MS",
     "catchups >= CATCHUP_RESPONSES and lag >= SEND_LAG_MS"),
    ("the late send alone is not a sign", "catchups >= CATCHUP_RESPONSES or lag >= SEND_LAG_MS",
     "catchups >= CATCHUP_RESPONSES"),
    ("the catch-up alone is not a sign", "catchups >= CATCHUP_RESPONSES or lag >= SEND_LAG_MS",
     "lag >= SEND_LAG_MS"),
    ("every stop is a freeze", "verdict = (FREEZE if touched else ENGINE_ALONE) if stop else None",
     "verdict = FREEZE if stop else None"),
    ("no stop is a freeze", "verdict = (FREEZE if touched else ENGINE_ALONE) if stop else None",
     "verdict = ENGINE_ALONE if stop else None"),
    ("the two verdicts are swapped", "verdict = (FREEZE if touched else ENGINE_ALONE) if stop else None",
     "verdict = (ENGINE_ALONE if touched else FREEZE) if stop else None"),
    ("a freeze without a silence", "verdict = (FREEZE if touched else ENGINE_ALONE) if stop else None",
     "verdict = FREEZE if touched else (ENGINE_ALONE if stop else None)"),
    ("the lag forgets the speed", "(t - trace_times[0]) * m) * 1000", "(t - trace_times[0])) * 1000"),
    ("the lag is not counted from the first send", "((s - start_times[0]) - (t - trace_times[0]) * m)",
     "(s - (t - trace_times[0]) * m)"),
    ("the schedule is not counted from the trace's first time", "- (t - trace_times[0]) * m)", "- t * m)"),
    ("the schedule is counted from the trace's second time", "- (t - trace_times[0]) * m)",
     "- (t - trace_times[1]) * m)"),
    ("C starts at 1 ms", "        longest, silences = 0.0, 0", "        longest, silences = 1.0, 0"),
    ("without a chunk size, a chunk carries two tokens",
     "def signs(level, trace_times, m, tokens_per_chunk_max=1):",
     "def signs(level, trace_times, m, tokens_per_chunk_max=2):"),
    ("a speed of 1 or less is refused", "or not m > 0:", "or not m > 1:"),
    ("the lag in seconds", "(t - trace_times[0]) * m) * 1000 for", "(t - trace_times[0]) * m) for"),
    ("F is the lag of the last send", "lag = max(send_lags(starts, trace_times, m))",
     "lag = send_lags(starts, trace_times, m)[-1]"),
    ("F is the smallest lag", "lag = max(send_lags(starts, trace_times, m))",
     "lag = min(send_lags(starts, trace_times, m))"),
    ("F is the largest lag in size, early sends too", "lag = max(send_lags(starts, trace_times, m))",
     "lag = max(abs(x) for x in send_lags(starts, trace_times, m))"),
    ("the last send is not read", "for s, t in zip(start_times, trace_times)]",
     "for s, t in zip(start_times[:-1], trace_times)]"),
    ("a level with a list missing passes", "    if missing:\n        raise ValueError(\"the level has no list",
     "    if False:\n        raise ValueError(\"the level has no list"),
    ("lists of different lengths pass", "    if not (len(starts) == len(gaps) == len(lens)):", "    if False:"),
    ("a level without a request passes", "    if not starts:\n", "    if False:\n"),
    ("a trace too short passes", "    if len(trace_times) < len(starts):", "    if False:"),
    ("any chunk size passes", "    if type(tokens_per_chunk_max) is not int or tokens_per_chunk_max < 1:",
     "    if False:"),
    ("a chunk size of 0 passes", "tokens_per_chunk_max < 1:", "tokens_per_chunk_max < 0:"),
    ("any speed passes", "    if isinstance(m, bool) or not isinstance(m, (int, float)) or not m > 0:",
     "    if False:"),
    ("a speed of 0 passes", "or not m > 0:", "or not m >= 0:"),
    ("a value that is not a number crashes", "    except TypeError as e:\n        raise ValueError(",
     "    except ZeroDivisionError as e:\n        raise ValueError("),
    ("read_level() keeps the whole file", "    return {k: data[k] for k in LEVEL_LISTS if k in data}",
     "    return data"),
    ("the command line prints what it read", "            read += 1\n",
     "            read += 1\n            print(open(path).read())\n"),
    ("a folder that is not a block is read",
     "        if not block.startswith(\"block_\") or not os.path.exists(summary):",
     "        if not os.path.exists(summary):"),
    ("the blocks are read in the folder's order", "    for block in sorted(os.listdir(run_dir)):",
     "    for block in os.listdir(run_dir):"),
    ("a level without a file is left out", "            yield block, entry, path if os.path.exists(path) else None",
     "            if os.path.exists(path):\n                yield block, entry, path"),
    ("a level not read does not change the exit code", "    return 1 if unread else 0", "    return 0"),
    ("the chunk size of the command line is not used",
     "g = signs(read_level(path), times, entry.get(\"sec_multiplier\"), tokens_per_chunk_max)",
     "g = signs(read_level(path), times, entry.get(\"sec_multiplier\"))"),
    ("the command line reads every level at speed 1",
     "g = signs(read_level(path), times, entry.get(\"sec_multiplier\"), tokens_per_chunk_max)",
     "g = signs(read_level(path), times, 1, tokens_per_chunk_max)"),
    ("a run that does not exist is not refused", "    if missing:\n        print(\"not found",
     "    if False:\n        print(\"not found"),
    ("the first run is not looked for", "for run in argv[2:]] if not os.path.exists(p)]",
     "for run in argv[3:]] if not os.path.exists(p)]"),
    ("the option takes the argument after its number too", "        argv = argv[:k] + argv[k + 2:]",
     "        argv = argv[:k] + argv[k + 3:]"),
    ("one token per chunk is refused on the command line", "or int(argv[k + 1]) < 1:", "or int(argv[k + 1]) <= 1:"),
    ("a refused command line does not say why", "        print(\"not found: %s\" % \", \".join(missing))",
     "        pass"),
]


def plants_wrong():
    """The planted defects that cannot be run as written: a place not found exactly once, no change, or no longer
    Python (such a defect would crash, and a crash must not pass for a defect seen)."""
    with open(os.path.join(HERE, "freeze4.py"), encoding="utf-8") as f:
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


def planted(old, new):
    path = os.path.join(HERE, "freeze4.py")
    with open(path, encoding="utf-8") as f:
        src = f.read()
    mod = types.ModuleType("freeze4_planted")
    mod.__file__ = path
    exec(compile(src.replace(old, new), path, "exec"), mod.__dict__)
    return mod


def main(argv):
    if len(argv) != 1 or not os.path.isdir(argv[0]) or os.listdir(argv[0]):
        print("usage: python3 -I -B test_freeze4.py <empty scratch folder>")
        return 2
    if plants_wrong():
        print("planted defects that cannot be run:\n  " + "\n  ".join(plants_wrong()))
        return 2
    base = suite(freeze4, os.path.join(argv[0], "base"))
    assert len({c[0] for c in base}) == len(base), "two checks have the same name"
    for c in base:
        print("%-6s %s%s" % ("ok" if c[1] else "FAILED", c[0], "" if c[1] else "  " + " ".join(str(x) for x in c[2:])))
    failed = [c[0] for c in base if not c[1]]
    held = {c[0] for c in base if c[1]}
    print("\nchecks: %d, failed: %d" % (len(base), len(failed)))
    missed = []
    for k, (label, old, new) in enumerate(PLANTS):
        try:
            seen = [c[0] for c in suite(planted(old, new), os.path.join(argv[0], "plant_%02d" % k))
                    if not c[1] and c[0] in held]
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
