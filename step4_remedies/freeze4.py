"""serve-ladder step 4: the freeze rule, as functions.

On a rented machine, the engines, the API servers and the client can stop together by fits and starts for
minutes: stops that come from under them, from the machine (their first cause is not proven). This module reads
the trace such a freeze leaves in what the bench already records (the client's detailed result of a level and
the trace's schedule), so that a frozen level is seen, written, and run again once. It has no effect at import:
it serves in the container, after each level, and on the PC.

The signs of a level:
  C  the longest silence: the longest time between two tokens of one response, seen from the client (the wait for
     the first token is not a silence); `silences_300` counts the silences of at least SILENCE_MS;
  E  the catch-ups: the responses that received at least CATCHUP_TOKENS tokens more than their chunks can carry
     (an API server that was held delivers at once the tokens the engine wrote meanwhile). A chunk carries one token;
     with MTP at three speculative tokens it carries up to four: `tokens_per_chunk_max` is 1 without MTP, 4 with;
  F  the worst lag of a send behind the trace's schedule, counted from the first send (the launcher's rule,
     step2_cost/modal_cost.py `_lags`).
The verdict, the same rule for every setup:
  "FREEZE"                C >= SILENCE_MS, and another program than the engine was touched in the same level: an API
                       server (E >= CATCHUP_RESPONSES) or the client (F >= SEND_LAG_MS). The level is not judged; it
                       runs again once, with the same texts;
  "ENGINE_ONLY_STOP"  C >= SILENCE_MS without the rest: a stop of the engine alone is not a freeze of the machine;
                       the level counts, and this is written;
  None                 no silence of SILENCE_MS: nothing.
Every threshold is inclusive. The verdict is decided on the raw values; round them only for the record.

Known limits. With MTP the sign E is weaker, so a freeze that does not touch the client can read as a stop of the
engine alone; the level then counts against MTP, never for it. F supposes a level that follows the
trace's schedule: under --max-concurrency the sends are late by design (the launcher does not ask them on time
either), and F then says nothing of the machine.

On the PC:
  PYTHONDONTWRITEBYTECODE=1 python3 -I -B freeze4.py <runs folder> <trace file> <run> [<run> ...]
      [--tokens-per-chunk-max N]
prints one line per level of each run (numbers only: this module never keeps nor prints a generated text) and exits
with 0, or with 1 when a level could not be read.
"""
import json
import os
import sys

SILENCE_MS = 300.0  # C: a response left at least this long between two of its tokens is a STOP
CATCHUP_TOKENS = 8  # E: a response with at least this many tokens more than its chunks can carry is a catch-up
CATCHUP_RESPONSES = 1  # the API server was late when at least this many responses are catch-ups
SEND_LAG_MS = 15.0  # F: the client was late when a send is at least this far behind the trace's schedule
FREEZE = "FREEZE"
ENGINE_ALONE = "ENGINE_ONLY_STOP"
LEVEL_LISTS = ("start_times", "itls", "output_lens")  # all the rule reads of a level's file


def _level_lists(level):
    """The three lists the rule reads, one entry per request; ValueError when the level cannot be read."""
    if not isinstance(level, dict):
        raise ValueError("the level is not a dict: %s" % type(level).__name__)
    missing = [k for k in LEVEL_LISTS if not isinstance(level.get(k), list)]
    if missing:
        raise ValueError("the level has no list %s" % ", ".join(missing))
    starts, gaps, lens = (level[k] for k in LEVEL_LISTS)
    if not (len(starts) == len(gaps) == len(lens)):
        raise ValueError("the level's lists do not have one entry per request: %d start_times, %d itls, %d "
                         "output_lens" % (len(starts), len(gaps), len(lens)))
    if not starts:
        raise ValueError("the level has no request")
    return starts, gaps, lens


def send_lags(start_times, trace_times, m):
    """The lag of each send behind the trace's schedule at speed m (ms, counted from the first send, in the order of
    the sends): the values of step2_cost/modal_cost.py `_lags`, not sorted."""
    return [((s - start_times[0]) - (t - trace_times[0]) * m) * 1000 for s, t in zip(start_times, trace_times)]


def signs(level, trace_times, m, tokens_per_chunk_max=1):
    """The signs of a freeze in one level, and the verdict.

    level: the dict of the level's file (its lists start_times, itls and output_lens, one entry per request);
    trace_times: the times of the trace, one per request, in the order of the sends (numbers: for the launcher's
    trace, [t["timestamp"] for t in TRACE]); m: the level's speed (--timed-trace-sec-multiplier);
    tokens_per_chunk_max: the most tokens one chunk can carry (1; 4 with MTP at three speculative tokens).

    Returns {"C_ms", "silences_300", "E", "F_ms", "verdict", "requests", "tokens_per_chunk_max"}: the raw values.
    Raises ValueError when the level cannot be read (a list missing, lists of different lengths, no request, values
    that are not numbers, fewer trace times than requests, a speed or a chunk size that is not a positive number): a
    level that cannot be read must never pass for a level without a freeze."""
    starts, gaps, lens = _level_lists(level)
    if type(tokens_per_chunk_max) is not int or tokens_per_chunk_max < 1:
        raise ValueError("tokens_per_chunk_max must be a whole number, at least 1: %r" % (tokens_per_chunk_max,))
    if isinstance(m, bool) or not isinstance(m, (int, float)) or not m > 0:
        raise ValueError("the speed m must be a positive number: %r" % (m,))
    if len(trace_times) < len(starts):
        raise ValueError("the trace has %d times for %d requests" % (len(trace_times), len(starts)))
    try:
        longest, silences = 0.0, 0
        for response in gaps:
            for gap in response:
                ms = gap * 1000
                if ms > longest:
                    longest = ms
                if ms >= SILENCE_MS:
                    silences += 1
        catchups = sum(1 for response, tokens in zip(gaps, lens)
                       if tokens - tokens_per_chunk_max * (len(response) + 1) >= CATCHUP_TOKENS)
        lag = max(send_lags(starts, trace_times, m))
        stop = longest >= SILENCE_MS
        touched = catchups >= CATCHUP_RESPONSES or lag >= SEND_LAG_MS
    except TypeError as e:
        raise ValueError("the level or the trace holds a value that is not a number: %s" % e)
    verdict = (FREEZE if touched else ENGINE_ALONE) if stop else None
    return {"C_ms": longest, "silences_300": silences, "E": catchups, "F_ms": lag, "verdict": verdict,
            "requests": len(starts), "tokens_per_chunk_max": tokens_per_chunk_max}


def describe(g):
    """One line for a log: C, E, F and the verdict of signs()."""
    return ("C %.0f ms (%d silences >= %.0f ms), E %d, F %.1f ms: %s"
            % (g["C_ms"], g["silences_300"], SILENCE_MS, g["E"], g["F_ms"], g["verdict"] or "no stop"))


def read_trace_times(path):
    """The times of a trace file (JSON lines, "timestamp"), in the order of the file."""
    times = []
    with open(path) as f:
        for line in f:
            if line.strip():
                times.append(json.loads(line)["timestamp"])
    return times


def read_level(path):
    """The lists the rule reads in a level's file, and nothing else: the generated texts are dropped with the rest
    of the file as soon as it is parsed."""
    with open(path) as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError("the level's file does not hold a JSON object")
    return {k: data[k] for k in LEVEL_LISTS if k in data}


def signs_of_files(level_path, trace_path, m, tokens_per_chunk_max=1):
    """signs() of a level's file and a trace file, for the PC. For several levels, read the trace once with
    read_trace_times() and call signs(read_level(path), times, m)."""
    return signs(read_level(level_path), read_trace_times(trace_path), m, tokens_per_chunk_max)


def levels_of_run(run_dir):
    """Each level a run recorded: (block's folder name, the level's entry in the block's summary.json, the path of
    its file or None when the level left no file), in the order of the blocks and of the levels."""
    for block in sorted(os.listdir(run_dir)):
        summary = os.path.join(run_dir, block, "summary.json")
        if not block.startswith("block_") or not os.path.exists(summary):
            continue
        with open(summary) as f:
            entries = json.load(f)["steps"]["levels"]
        for entry in entries:
            path = os.path.join(run_dir, block, entry["name"] + ".json")
            yield block, entry, path if os.path.exists(path) else None


def main(argv):
    tokens_per_chunk_max = 1
    if "--tokens-per-chunk-max" in argv:
        k = argv.index("--tokens-per-chunk-max")
        if k + 1 >= len(argv) or not argv[k + 1].isdigit() or int(argv[k + 1]) < 1:
            print("--tokens-per-chunk-max takes a whole number, at least 1")
            return 2
        tokens_per_chunk_max = int(argv[k + 1])
        argv = argv[:k] + argv[k + 2:]
    if len(argv) < 3:
        print("usage: python3 -I -B freeze4.py <runs folder> <trace file> <run> [<run> ...] "
              "[--tokens-per-chunk-max N]")
        return 2
    missing = [p for p in [argv[1]] + [os.path.join(argv[0], run) for run in argv[2:]] if not os.path.exists(p)]
    if missing:
        print("not found: %s" % ", ".join(missing))
        return 2
    times = read_trace_times(argv[1])
    read = stops = unread = 0
    print("run | block | level | kind | m | requests | C longest silence (ms) | silences >= %.0f ms | E catch-ups | "
          "F worst send lag (ms) | verdict" % SILENCE_MS)
    for run in argv[2:]:
        for block, entry, path in levels_of_run(os.path.join(argv[0], run)):
            head = "%s | %s | %s | %s | %s" % (run, block, entry["name"], entry.get("kind"),
                                              entry.get("sec_multiplier"))
            try:
                if path is None:
                    raise ValueError("the level left no file")
                g = signs(read_level(path), times, entry.get("sec_multiplier"), tokens_per_chunk_max)
            except ValueError as e:  # a file that is not JSON is a ValueError too
                unread += 1
                print("%s | not read: %s" % (head, e))
                continue
            read += 1
            stops += g["verdict"] is not None
            print("%s | %d | %.0f | %d | %d | %.1f | %s" % (head, g["requests"], g["C_ms"], g["silences_300"],
                                                           g["E"], g["F_ms"], g["verdict"] or "-"))
    print()
    print("levels read: %d; with a stop (a silence >= %.0f ms): %d; not read: %d" % (read, SILENCE_MS, stops, unread))
    return 1 if unread else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
