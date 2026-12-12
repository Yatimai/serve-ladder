"""serve-ladder step3_tail: the tests of write_tables.py, end to end on the fabricated worlds of the other tests.

Usage: PYTHONDONTWRITEBYTECODE=1 python3 -I -B test_write_tables.py <empty scratch folder>
Prints one line per check and the counts; exit code 0 when every check holds and every planted defect is seen.

A fabricated run: the run folder of test_ab_check.py (two margin blocks and a block under nsys), the block with the
step recorder of test_gap_tables.py, the reports of test_kernel_table.py. The four programs that read write their
files in a tables folder (the level at the heavier load is a copy of the other one, renamed, with no request set
apart and a rate of 5.76 requests/s), then write_tables.py writes its two files. The checks: every published text is
there word for word with the numbers expected; nothing estimated in the measured file; the cases where a table or a
sentence is not written; what is said beside tables A and B (the requests of the level in no column, the row "engine
CPU", the launch of the next step); a level sent again; the dry-run mode; the refusals. Then the loads where the
level with the step recorder and the level without it are not both read, on the files ab_check.py writes for other
fabricated runs and on files changed by hand so that each condition is alone to say no.

Planted defects: each one is a change of write_tables.py's text, loaded as a module; the same checks must then fail.
"""
import contextlib
import io
import json
import os
import re
import shutil
import sys
import types

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ab_check  # noqa: E402
import gap_tables  # noqa: E402
import kernel_table  # noqa: E402
import remedies_rule  # noqa: E402
import step3_texts as texts  # noqa: E402
import test_ab_check as ab_world  # noqa: E402
import test_gap_tables as gap_world  # noqa: E402
import test_kernel_table as kernel_world  # noqa: E402
import write_tables  # noqa: E402

RESULTS, QUIET = [], [False]
RUN_ID = "step3_measure_20261206_1"
WITH = "block_00_plain-tail"


def check(name, ok, detail=""):
    RESULTS.append((name, bool(ok)))
    if not QUIET[0]:
        print("%s %s%s" % ("ok  " if ok else "FAIL", name, "" if ok or not detail else ": %s" % (detail,)))


def quiet(fn, *args):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        return fn(*args), buf.getvalue()


def prepare(root):
    """The run folder and the tables folder, written by the real programs on the fabricated worlds."""
    def more(run):
        run["settings"].update({"trace_md5": "208a9e8372916e695a429ace5d131859",
                                "texts": {"meta": {"md5": "26f8be884a7797b6f0b324f15a822461"}, "sets": []}})
        run["state"].update({"run_id": RUN_ID, "router_version": "0.1.17", "end": "2026-12-06 12:37:03",
                             "containers": [{"start": "2026-12-06 11:00:00"}]})
    run = ab_world.write_run(os.path.join(root, "run"), edit=more)
    path = os.path.join(run, WITH, "summary.json")
    with open(path) as f:
        summary = json.load(f)
    summary["tail"] = {"versions": {"vllm": "0.34.0"}}
    with open(path, "w") as f:
        json.dump(summary, f)
    os.makedirs(os.path.join(run, "block_02_plain-nsys"))
    with open(os.path.join(run, "block_02_plain-nsys", "summary.json"), "w") as f:
        json.dump({"tail": {"versions": {"vllm": "0.34.0"}}, "steps": {"levels": [
            {"name": "warmup_01_m4", "role": "warmup", "num_prompts": 656},
            {"name": "level_02_m7p92", "role": "fixed", "num_prompts": 1000}]}}, f)
    block, tables = os.path.join(root, "world", WITH), os.path.join(root, "tables")
    os.makedirs(tables)
    world = gap_world.build_world(block)
    with open(os.path.join(block, "nsys_copy0.nsys-rep"), "w") as f:
        f.write("a report\n")
    proj, kern = kernel_world.write_reports(os.path.join(root, "reports"), world["copies"]["0"])
    codes = [quiet(gap_tables.main, [block, tables])[0], quiet(ab_check.main, [run, tables])[0],
             quiet(kernel_table.main, [block, tables, "--reports", proj, kern])[0]]
    codes.append(quiet(remedies_rule.main, [os.path.join(tables, "gap_tables_%s.json" % gap_world.LEVEL),
                                            os.path.join(tables, "ab_check.json"), tables])[0])
    change("kernel_table.json", lambda doc: doc.update(block_folder="block_02_plain-nsys"))(tables)
    for end in ("", "_estimated"):  # the level at the heavier load: a renamed copy, complete, at 5.76 requests/s
        with open(os.path.join(tables, "gap_tables_%s%s.json" % (gap_world.LEVEL, end))) as f:
            doc = json.load(f)
        doc["level"] = "level_02_m7p92"
        if not end:
            doc.update({"load_multiplier": 7.92, "rate_rps": 5.76, "requests": 4005})
            doc["table_a"]["kept"] = doc["table_a"]["m"]
        with open(os.path.join(tables, "gap_tables_level_02_m7p92%s.json" % end), "w") as f:
            f.write(json.dumps(doc, indent=1) + "\n")
    with open(os.path.join(root, "prices.json"), "w") as f:
        json.dump({RUN_ID: {"usd": 30.0}}, f)
    return run, tables, codes


def write(mod, root, name, run, tables, extra=(), edit=None):
    """Run write_tables.py on a copy of the tables folder (edit changes the copy first): (code, measured, private)."""
    t2, out = os.path.join(root, name, "tables"), os.path.join(root, name, "out")
    shutil.copytree(tables, t2)
    os.makedirs(out)
    if edit:
        edit(t2)
    code, text = quiet(mod.main, [run, t2, out] + list(extra))
    got = []
    for fname in ("tables.md", "tables_private.md"):
        path = os.path.join(out, fname)
        got.append(open(path).read() if os.path.isfile(path) else None)
    return code, got[0], got[1], text


def change(fname, fn):
    def edit(folder):
        path = os.path.join(folder, fname)
        with open(path) as f:
            doc = json.load(f)
        fn(doc)
        with open(path, "w") as f:
            f.write(json.dumps(doc, indent=1) + "\n")
    return edit


def sent_later(m, rank, name, place):
    """A level of a fabricated block, sent at another place of its server start: it takes the text set of that place."""
    return ab_world.level(m, ab_world.BASE[rank][m], name=name, text_set={"place": place, "md5": "set-%d" % place},
                          plugin_proof={"ok": True, "lines": ["md5 of the prompts sent at place %d" % place]})


def without_late(run):
    """The block without the step recorder, after a late client at the load of the published figure: the level sent
    again takes the next text set and is not read; its level at the heavier load is."""
    run["blocks"][2]["levels"][1][0]["client_on_time"] = False
    run["blocks"][2]["levels"].append(sent_later(9.42, 2, "level_04_m9p42", 4))


def with_not_read(run):
    """The level with the step recorder is not read at the load of the published figure."""
    run["blocks"][1]["levels"][1][0]["errors"] = 3


def compared(root, name, edit, then=None):
    """An edit of a tables folder: its comparison's file becomes the one ab_check.py writes for another fabricated
    run (written once per name); then(folder) changes the folder after that."""
    side = os.path.join(root, "compared_" + name)
    if not os.path.isdir(side):
        os.makedirs(side)
        quiet(ab_check.main, [ab_world.write_run(os.path.join(root, "run_" + name), edit=edit), side])

    def into(folder):
        shutil.copy(os.path.join(side, "ab_check.json"), os.path.join(folder, "ab_check.json"))
        if then:
            then(folder)
    return into


def suite(mod, root):
    run, tables, codes = prepare(root)
    check("the four programs that read wrote their files (the rule waits: a request of the list is set apart)",
          codes == [0, 0, 0, 2], codes)
    prices = ["--prices", os.path.join(root, "prices.json")]
    code, md, private, text = write(mod, root, "base", run, tables, prices)
    check("the program ends with code 0 and writes its two files", code == 0 and md and private, text)
    if not md:
        return
    lines = md.split("\n")
    with open(os.path.join(tables, "gap_tables_%s.json" % gap_world.LEVEL)) as f:
        doc = json.load(f)
    n, a, b = doc["sentence"], doc["table_a"], doc["table_b"]
    check("the first line is the program's own, and no dry-run line", lines[0] == write_tables.FIRST_LINE
          and "DRY RUN" not in md and "DRY RUN" not in private)
    title = "Table A. " + texts.A_TITLE.format(rps="4.8", m=9, n40=1)
    check("table A at 4.8: its title, its header, its eight rows in order", title in lines and texts.A_HEAD in lines
          and [x.split(" | ")[0][2:] for x in lines[lines.index(title) + 4:lines.index(title) + 12]]
          == [name for _, name in texts.A_ROWS], lines[lines.index(title):lines.index(title) + 5] if title in lines
          else md[:300])
    rows = {r["key"]: r for r in a["rows"]}
    first = lines[lines.index(title) + 4] if title in lines else ""
    check("table A: a row as written (total to the tenth, share, medians to the hundredth)", first == (
        "| %s | %.1f | %.1f%% | %.2f | %.2f | %.2f |" % (texts.A_ROWS[0][1], rows["fwd"]["total_ms"], rows["fwd"][
            "share_pct"], rows["fwd"]["median_ms"], rows["fwd"]["others_median_ms"][0],
            rows["fwd"]["others_median_ms"][1])), first)
    last = lines[lines.index(title) + 11] if title in lines else ""
    check("table A: the last row carries 100%", last.startswith("| the gap, as the client measured it | ")
          and " | 100% | " in last, last)
    check("table A at 4.8: no sentence, a request of the list is set apart, and the count is written by reason",
          "No sentence: requests of the list set apart from the table: 1 of 9." in lines
          and "Set apart from the table: 1 of the 9 requests (its number of gaps is not its number of output tokens "
              "minus one: 1)." in lines, [x for x in lines if x.startswith("Set apart")])
    check("under table A, always: the requests of the level in no column", lines.count(
        texts.PROPOSED["A_LEVEL_APART"].format(n=2, requests=900)) == 1 and lines.count(
        texts.PROPOSED["A_LEVEL_APART"].format(n=2, requests="4,005")) == 1 and sum(
        a["set_apart_in_level"].values()) == 2, [x for x in lines if x.startswith("Requests of the level")])
    title57 = "Table A. " + texts.A_TITLE.format(rps="5.7", m=9, n40=1)
    sentence = texts.SENTENCE.format(a=7, m=9, b=write_tables.up_tenth(n["b_pct"]), c="100.0", x="8.1")
    check("table A at 5.7 (the rate 5.76 rounded down): its title and the measured sentence", title57 in lines
          and sentence in lines and lines.index(sentence) > lines.index(title57), sentence)
    check("the sentence's base rate is rounded up to the tenth", write_tables.up_tenth(n["b_pct"]) == "21.6"
          and 21.5 < n["b_pct"] < 21.56, n["b_pct"])
    check("the line under the sentence", texts.SENTENCE_LINE.format(p="6,300", q="9,400", r="1", s=3, a=7) in lines)
    states = a["prep_by_launch_state_ms"]
    check("under table A: busy - fwd by the state at the launch, and the engine CPU note", texts.PROPOSED[
        "A_PREP_STATES"].format(total="%.1f" % sum(states.values()), bottleneck="%.1f" % states["gpu_bottleneck"],
                                empty="%.1f" % states["stream_empty"], other="0.0") in lines
        and (texts.PROPOSED["CPU_NOTE"].format(n=1, fwd="%.1f" % a["engine_cpu_beside"]["fwd_ms"],
                                               busy="%.1f" % a["engine_cpu_beside"]["busy_ms"]) + " "
             + texts.PROPOSED["A_CPU_NEXT"].format(k=0, ms="0.0")) in lines
        and not any(texts.PROPOSED["A_CPU_LAUNCH"][:40] in x for x in lines))
    check("under table A: the engine CPU intervals over every gap over 40 ms of the level", lines.count(
        texts.PROPOSED["A_CPU_LEVEL"].format(n40=3, n=1, k=0, ms="0.0")) == 2 and a["engine_cpu_in_level"]["all"][
            "next_step_mixed"] == 1)
    check("the scope line under tables A, B and C of each load", lines.count(
        "One run of 900 requests in one container.") == 3 and lines.count(
        "One run of 4,005 requests in one container.") == 3)
    title_b = "Table B. " + texts.B_TITLE.format(rps="4.8", m=9, n450=1)
    check("table B: its title, its header, its twelve rows in order, the line under it", title_b in lines
          and texts.B_HEAD in lines and [x.split(" | ")[0][2:] for x in lines[lines.index(title_b) + 4:lines.index(
              title_b) + 16]] == [name for _, name in texts.B_ROWS] and texts.B_UNDER in lines
          and texts.PROPOSED["B_BACK_NEGATIVE"].format(n=1) in lines)
    note_b = texts.PROPOSED["CPU_NOTE"].format(n=1, fwd="39.0", busy="39.3")
    check("under table B: the engine CPU note of the list, word for word the first sentence of table A's",
          lines.count(note_b) == 2 and title_b in lines and lines.index(note_b) > lines.index(title_b)
          and b["engine_cpu_beside"]["intervals"] == 1,
          [x for x in lines if x.startswith("Intervals in the row")])
    check("under table B, always: the engine CPU intervals over every request, and the requests without lines",
          lines.count(texts.PROPOSED["B_CPU_LEVEL"].format(n=1, fwd="39.0", busy="39.3")) == 2
          and lines.count(texts.PROPOSED["B_LEVEL_APART"].format(n=0, requests=900)) == 2,
          [x for x in lines if x.startswith("Requests of the level")])
    c_rows = [x for x in lines if x.startswith("| 1-4 | ") or x.startswith("| 5-8 | ")]
    cells = sum(1 for row in doc["table_c"]["rows"] for cell in row["cells"].values() if cell["n"])
    check("table C: its header and one row per cell that holds steps", texts.C_HEAD in lines and len(c_rows) == 2 * cells
          and any(x.startswith("| 1-4 | over 8,192 tokens in all: no CUDA graph | ") for x in c_rows)
          and any(x.startswith("| 1-4 | over 4,096, at most 8,192 tokens in all | ") for x in c_rows)
          and any(x.startswith("| 1-4 | 0 | ") for x in c_rows), (len(c_rows), cells))
    title_d = "Table D. " + texts.D_TITLE.format(requests="1,000", n="600")
    check("table D: its title with the load, the requests of its run and the window, its header", title_d in lines
          and title_d.endswith("at the load of the 5.7 requests/s run (the first 1,000 requests of the trace), copy 0 "
                               "under nsys, a window of 600 steps") and texts.D_HEAD in lines
          and not any("(copy under nsys)" in x for x in lines), [x for x in lines if x.startswith("Table D")])
    check("table D: a type with fewer than 10 steps says so, a filled type gives five kernels",
          "| mixed, over 8,192 tokens in all: no CUDA graph | 3 | fewer than 10 steps in the window | | |" in lines
          and "| mixed, over 4,096 prompt tokens read, at most 8,192 tokens in all | 3 | fewer than 10 steps in the "
              "window | | |" in lines
          and "| mixed, 1,025-2,048 prompt tokens read | 0 | fewer than 10 steps in the window | | |" in lines
          and sum(1 for x in lines if x.startswith("| decode only | ")) == 5
          and sum(1 for x in lines if x.startswith("| mixed, 1-512 prompt tokens read | ")) == 5)
    check("table D: a kernel's row (median to the thousandth of a ms, share)", any(
        x.startswith("| decode only | ") and " | sampler_kernel | 0.100 | " in x for x in lines))
    with open(os.path.join(tables, "kernel_table.json")) as f:
        stop = json.load(f)["stop_after_window_s"]
    check("under table D: the stop of the copy under nsys", texts.NSYS_LIMIT.format(stop_s="%.1f" % stop) in lines)
    e_rows = lines[lines.index(texts.E_HEAD) + 2:lines.index(texts.E_HEAD) + 7] if texts.E_HEAD in lines else []
    check("table E: its header, four rows, the load of the published figure first", e_rows == [
        "| 4.8 | 1 | yes | 15 | 0 | 6.50 | 80.5 | %s | %s | 30 |" % (p99(15, 6.50), "80.5"),
        "| 4.8 | 2 | no | 10 | 0 | 6.42 | 79.8 | %s | %s | 20 |" % (p99(10, 6.42), "79.8"),
        "| 5.7 | 1 | yes | 20 | 0 | 6.90 | 85.5 | %s | %s | 40 |" % (p99(20, 6.90, 4005), "85.5"),
        "| 5.7 | 2 | no | 15 | 0 | 6.85 | 84.8 | %s | %s | 30 |" % (p99(15, 6.85, 4005), "84.8"), ""], e_rows)
    ab48 = ("With the step recorder, at 4.8 requests/s: 15 requests over 40 ms per output token, against 10 without "
            "it in the same container; mean time per output token 6.50 ms, against 6.42 ms.")
    ab57 = ("With the step recorder, at 5.7 requests/s: 20 requests over 40 ms per output token, against 15 without "
            "it in the same container; mean time per output token 6.90 ms, against 6.85 ms.")
    check("under table E, the numbers of the two levels side by side, word for word, once per load, the load of the "
          "published figure first", lines.count(ab48) == 1 and lines.count(ab57) == 1
          and lines.index(texts.E_HEAD) < lines.index(ab48) < lines.index(ab57)
          and not any(x.startswith("No sentence at") for x in lines),
          [x for x in lines if x.startswith(("With", "No sentence"))])
    check("the lines of provenance", "Machines: machine 1 %s ($0.0051520 per second, rounded to 7 decimals)." % RUN_ID
          in lines and "vLLM 0.34.0; vllm-router 0.1.17; trace 208a9e83; text sets meta 26f8be88." in lines
          and lines.index("vLLM 0.34.0; vllm-router 0.1.17; trace 208a9e83; text sets meta 26f8be88.") == len(lines) - 2)
    check("the measured file holds nothing estimated, nor the rule's result", "estimat" not in md.lower()
          and "first size" not in md and "case 3" not in md)
    check("the private file holds the estimated block and the rule's result", private.count(
        "| estimated, not published | total (ms) | share of the gaps' fwd |") == 2 and "ESTIMATED: the same step "
        "without the other prompts was not observed" in private and "other requests' prompt reading: fwd beyond the "
        "reference step" in private and "Not applied: requests of the list are set apart from table A (1 of 9): the "
        "rule waits for a decision." in private and "case 3" not in private, private)

    def complete(folder):  # the list of the level at 4.8 made complete, and the rule applied on it
        name = "gap_tables_%s.json" % gap_world.LEVEL
        change(name, lambda d: d["table_a"].update(kept=d["table_a"]["m"]))(folder)
        quiet(remedies_rule.main, [os.path.join(folder, name), os.path.join(folder, "ab_check.json"), folder])
    code, md13, private13, _ = write(mod, root, "rule_applied", run, tables, prices, complete)
    check("the rule applied on a complete list: its case, the row outside the step and the README's note are in the "
          "private file only", code == 0 and "case 3: A = 7 of 9, B = 0.455, x = 8.1; first size 1024." in private13
          and texts.REMEDY_CASE_3.format(row=texts.A_ROWS[5][1]) in private13
          and texts.PROPOSED["REMEDY_CPU_NOTE"].format(n="1", k="0", ms="0.0", launch="0.0") in private13.split("\n")
          and "case 3" not in md13 and "of these gaps" not in md13, private13)

    # what is said beside, on numbers that differ between the list and the level
    def beside(doc):
        doc["table_a"]["engine_cpu_beside"].update({"next_step_mixed": 1, "next_step_mixed_ms": 37.674,
                                                    "next_step_launch_ms": 36.081, "next_step_launch_median_ms": 36.081})
        doc["table_a"]["engine_cpu_in_level"]["over_40_ms"].update({
            "intervals": 1085, "next_step_mixed": 1085, "next_step_mixed_ms": 49949.25, "next_step_launch_ms": 47968.88,
            "next_step_launch_median_ms": 42.8207})
        doc["table_b"].update({"without_lines_in_level": 3, "engine_cpu_in_level": {
            "intervals": 554, "fwd_ms": 21937.98, "busy_ms": 22532.86}})
    code, md14, _, _ = write(mod, root, "beside", run, tables, prices, change(
        "gap_tables_%s.json" % gap_world.LEVEL, beside))
    l14 = (md14 or "").split("\n")
    check("under table A: the time the call that launched the next step took, for the list and for the level",
          code == 0 and (texts.PROPOSED["CPU_NOTE"].format(n=1, fwd="%.1f" % a["engine_cpu_beside"]["fwd_ms"],
                                                           busy="%.1f" % a["engine_cpu_beside"]["busy_ms"])
                         + " In 1 of them (37.7 ms), the next step also read another request's prompt. The call that "
                         "launched that next step took 36.1 ms of these intervals (median 36.08 ms per interval).")
          in l14 and ("Intervals in the row \"engine CPU\" over every gap over 40 ms of the level (3 gaps): 1,085 "
                      "(part of that row may have been GPU work); in 1,085 of them (49,949.2 ms), the next step also "
                      "read another request's prompt. The call that "
                      "launched that next step took 47,968.9 ms of these intervals (median 42.82 ms per interval).")
          in l14, [x for x in l14 if "engine CPU" in x])
    check("under table B: the level's own numbers, not the list's", texts.PROPOSED["B_CPU_LEVEL"].format(
        n=554, fwd="21,938.0", busy="22,532.9") in l14 and texts.PROPOSED["B_LEVEL_APART"].format(
            n=3, requests=900) in l14 and note_b in l14, [x for x in l14 if x.startswith(("Intervals", "Requests"))])

    # a level sent again: two levels at one load in the block with the step recorder
    def again(read):
        def edit(folder):
            for end in ("", "_estimated"):
                with open(os.path.join(folder, "gap_tables_%s%s.json" % (gap_world.LEVEL, end))) as f:
                    doc = json.load(f)
                doc["level"] = "level_05_m9p42"
                if not end:
                    doc["table_a"]["n40"] = 0  # so that its title differs
                with open(os.path.join(folder, "gap_tables_level_05_m9p42%s.json" % end), "w") as f:
                    f.write(json.dumps(doc, indent=1) + "\n")

            def rows(doc):
                load = [x for x in doc["loads"] if x["load_multiplier"] == 9.42][0]
                for r in load["rows"]:
                    if r["step_recorder"]:
                        r["level"] = read
                if read is None:
                    load["rows"] = [r for r in load["rows"] if not r["step_recorder"]]
                    load.update({"compared": False,
                                 "not_compared_reason": "the level with the step recorder is not read at this load"})
            change("ab_check.json", rows)(folder)
        return edit
    title_again = "Table A. " + texts.A_TITLE.format(rps="4.8", m=9, n40=0)
    not_read = "the level with the step recorder and the level without it are not both read at this load"
    no_table = "No table: " + not_read + " (%s requests/s)."
    no_sentence = "No sentence at %s requests/s: " + not_read + "."
    code, md15, _, text = write(mod, root, "again_read", run, tables, prices, again("level_05_m9p42"))
    check("a level sent again: the tables come from the level the comparison read", code == 0 and md15
          and title_again in md15 and title not in md15 and title57 in md15, text)
    code, md16, _, text = write(mod, root, "again_none", run, tables, prices, again(None))
    check("a level sent again that the comparison did not read: no table at this load, the rest is written",
          code == 0 and md16 and no_table % "4.8" in md16
          and title not in md16 and title_again not in md16 and title57 in md16 and title_d in md16
          and texts.E_HEAD in md16, text)
    hexes = re.findall(r"(?<![0-9a-f])[0-9a-f]{8,}(?![0-9a-f])", md.replace(RUN_ID, "the run"))
    check("the measured file gives no md5 but the first eight characters of the trace's and of the text sets'",
          hexes == ["208a9e83", "26f8be88"] and "code" not in md.lower().replace("decode", ""), hexes)
    for value, want in ((4.7999999, "4.7"), (4.8, "4.8"), (4000 / 833.0, "4.8"), (5.76, "5.7"), (0.09, "0.0")):
        check("requests per second rounded down: %r is %s" % (value, want), mod.down_tenth(value) == want)
    for value, want in ((33.52, "33.6"), (33.5, "33.5"), (1234.01, "1,234.1"), (0.0, "0.0")):
        check("a p99 or a base rate rounded up: %r is %s" % (value, want), mod.up_tenth(value) == want)
    check("counts and times as written", [mod.count(4000), mod.count(6200.5), mod.count(1), mod.ms(-0.0001, 2),
                                          mod.ms(None, 2), mod.ms(1234.56, 1), mod.ms(-0.26, 2)]
          == ["4,000", "6,200.5", "1", "0.00", "", "1,234.6", "-0.26"])
    # without prices
    code, md2, _, _ = write(mod, root, "no_prices", run, tables)
    check("without prices: no line Machines, the versions' line is there", code == 0 and "Machines:" not in md2
          and "vLLM 0.34.0; vllm-router 0.1.17" in md2)
    # a load where the two levels are not both read
    def not_both(doc):
        load = [x for x in doc["loads"] if x["load_multiplier"] == 7.92][0]
        load.update({"compared": False, "not_compared_reason": "the level without the step recorder is not read at "
                                                               "this load"})
    code, md4, private4, _ = write(mod, root, "ab_none", run, tables, prices, change("ab_check.json", not_both))
    check("the two levels not both read at 5.7: its tables are not written, the reason is, those at 4.8 are",
          code == 0 and title57 not in md4 and no_table % "5.7" in md4.split("\n") and title in md4
          and no_sentence % "5.7" in md4.split("\n") and ab48 in md4 and ab57 not in md4
          and private4.count("| estimated, not published |") == 1, md4[:400])

    def check_fails(doc):
        doc["all_checks_hold"] = False
        doc["no_table_reason"] = "a check fails (joined)"
        for key in ("table_a", "table_b", "table_c", "sentence", "mixed_steps_by_size"):
            doc.pop(key)
    code, md5_, _, _ = write(mod, root, "check_fails", run, tables, prices,
                             change("gap_tables_%s.json" % gap_world.LEVEL, check_fails))
    check("a check of the analysis fails: no table, the reason written", code == 0
          and "No table: a check fails (joined)." in md5_ and title not in md5_ and title57 in md5_)

    def no_x(doc):
        doc["sentence"].update({"x": None, "x_rounded_down": None})
    code, md6, _, _ = write(mod, root, "no_x", run, tables, prices, change("gap_tables_level_02_m7p92.json", no_x))
    check("the ratio without a value: no sentence, the reason written", code == 0 and sentence not in md6
          and "No sentence: no step that also read another request's prompt has both its GPU time and a reference."
          in md6)
    def no_rate(doc):
        doc["rate_rps"] = None
    code, md12, _, text = write(mod, root, "no_rate", run, tables, prices, change("gap_tables_level_02_m7p92.json", no_rate))
    check("a level without a rate is refused, nothing written", code == 2 and md12 is None and "has no rate" in text, text)
    # another block's file, and the dry-run mode
    def other_block(doc):
        doc["block_folder"] = "block_02_plain-nsys"
    edit = change("gap_tables_%s.json" % gap_world.LEVEL, other_block)
    code, md9, _, text = write(mod, root, "other_block", run, tables, prices, edit)
    check("a file of gap_tables.py from the block under nsys is refused", code == 2 and md9 is None, text)

    def dry(folder):
        edit(folder)
        os.remove(os.path.join(folder, "gap_tables_level_02_m7p92.json"))
        change("ab_check.json", lambda doc: [x.update({"compared": False}) for x in doc["loads"]])(folder)
    code, md10, private10, text = write(mod, root, "dry", run, tables, prices + ["--dry-run"], dry)
    check("--dry-run: the tables are written from the block under nsys, without the comparison, and both files say "
          "they are not for publication", code == 0 and md10.split("\n")[1] == write_tables.DRY_RUN_LINE
          and private10.split("\n")[1] == write_tables.DRY_RUN_LINE and title in md10
          and "One run of 900 requests in one container." in md10 and title57 not in md10, text)
    # the two levels not both read at a load, on the files ab_check.py writes for other fabricated runs
    estimated = "| estimated, not published | total (ms) | share of the gaps' fwd |"
    for name, edit, label, rows in (
            ("late", without_late, "the level without the step recorder sent again with another text set", [
                "| 4.8 | 1 | yes | 15 | 0 | 6.50 | 80.5 | %s | %s | 30 |" % (p99(15, 6.50), "80.5")]),
            ("with", with_not_read, "the level with the step recorder not sent as planned", [
                "| 4.8 | 2 | no | 10 | 0 | 6.42 | 79.8 | %s | %s | 20 |" % (p99(10, 6.42), "79.8")])):
        code, md25, private25, text = write(mod, root, name, run, tables, prices, compared(root, name, edit))
        l25 = (md25 or "").split("\n")
        e_rows = l25[l25.index(texts.E_HEAD) + 2:l25.index(texts.E_HEAD) + 6] if texts.E_HEAD in l25 else []
        check("%s at 4.8: no table and no sentence there, the reason written; table E gives the levels read; the "
              "other load is written" % label, code == 0 and no_table % "4.8" in l25 and no_sentence % "4.8" in l25
              and title not in l25 and ab48 not in l25 and "against 10 without" not in md25 and title57 in l25
              and ab57 in l25 and e_rows[:1] == rows and e_rows[1:3] == [x for x in lines if x.startswith("| 5.7 | ")]
              and e_rows[3] == "" and private25.count(estimated) == 1, text)
    code, md31, _, text = write(mod, root, "late_again", run, tables, prices,
                                compared(root, "late", without_late, again("level_05_m9p42")))
    check("the two levels not both read, and two levels at one load in the block with the step recorder: no table at "
          "that load", code == 0 and md31 and title_again not in md31 and title not in md31 and title57 in md31, text)

    def by_hand(fn):  # the file of the base, changed at the load of the published figure
        return change("ab_check.json", lambda doc: fn([x for x in doc["loads"] if x["load_multiplier"] == 9.42][0]))
    for name, fn, rps, label in (
            ("hand_false", lambda x: x.update(compared=False), "4.8", "a file that says the levels are not both read"),
            ("hand_silent", lambda x: x.pop("compared"), "4.8", "a file that does not say"),
            ("hand_rate", lambda x: x.update(rate_rps=None), "9.42 (load)", "levels read that share no rate"),
            ("hand_with", lambda x: x.update(rows=[r for r in x["rows"] if not r["step_recorder"]]), "4.8",
             "no row with the step recorder"),
            ("hand_without", lambda x: x.update(rows=[r for r in x["rows"] if r["step_recorder"]]), "4.8",
             "no row without the step recorder"),
            ("hand_two", lambda x: x["rows"].append(dict(x["rows"][-1], block=3)), "4.8",
             "two rows without the step recorder")):
        code, md28, _, text = write(mod, root, name, run, tables, prices, by_hand(fn))
        l28 = (md28 or "").split("\n")
        check("%s: no table and no sentence at that load, those of the other load written" % label, code == 0
              and no_table % "4.8" in l28 and no_sentence % rps in l28 and title not in l28 and ab48 not in l28
              and title57 in l28 and ab57 in l28, text)
    code, md32, _, text = write(mod, root, "option", run, tables, prices + ["--verbose"])
    check("an option the program does not know is refused, nothing written", code == 2 and md32 is None
          and text.startswith("usage: "), text)
    # refusals
    code, _, _, text = write(mod, root, "no_ab", run, tables, prices, lambda folder: os.remove(os.path.join(
        folder, "ab_check.json")))
    check("a missing file of ab_check.py: code 2, nothing written", code == 2 and "ab_check.json" in text)
    code, md11, _, text = write(mod, root, "no_kernels", run, tables, prices, lambda folder: os.remove(os.path.join(
        folder, "kernel_table.json")))
    no_d = texts.PROPOSED["NO_TABLE_D"].format(reason=texts.PROPOSED["NSYS_MISSING"])
    check("a missing file of kernel_table.py: no table D, a line that says so, tables A to C and E written",
          code == 0 and md11 is not None and no_d in md11.split("\n") and title in md11 and texts.E_HEAD in md11
          and not any(x.startswith("| decode only | ") for x in md11.split("\n")), text)
    out = os.path.join(root, "foreign")
    os.makedirs(out)
    with open(os.path.join(out, "tables.md"), "w") as f:
        f.write("someone else's file\n")
    code, text = quiet(mod.main, [run, tables, out])
    with open(os.path.join(out, "tables.md")) as f:
        check("a file the program did not write is not overwritten", code == 2 and f.read() == "someone else's file\n")
    before = sorted(os.listdir(run))
    inside = os.path.join(run, "out")
    os.makedirs(inside)
    code, text = quiet(mod.main, [run, tables, inside])
    check("the output folder cannot be inside the run folder", code == 2 and os.listdir(inside) == [])
    os.rmdir(inside)
    check("the run folder is as it was", sorted(os.listdir(run)) == before)


def p99(slow, mean, n=4000):
    """The p99 per output token of a fabricated level of n requests (4,000, or 4,005 at the heavier load), rounded
    up to the tenth."""
    return write_tables.up_tenth(ab_check.percentile(
        [60.0] * slow + [ab_world.row_base(slow, mean, n)] * (n - 5 - slow), 99))


PLANTS = [
    ("requests per second rounded to the nearest", "    return \"%.1f\" % (math.floor(round(x / 0.1, 6)) * 0.1)",
     "    return \"%.1f\" % x"),
    ("the base rates rounded down", "b=up_tenth(n[\"b_pct\"]), c=up_tenth(n[\"c_pct\"])",
     "b=down_tenth(n[\"b_pct\"]), c=down_tenth(n[\"c_pct\"])"),
    ("the ratio with two decimals", "x=\"%.1f\" % n[\"x_rounded_down\"]", "x=\"%.2f\" % n[\"x_rounded_down\"]"),
    ("the sentence written though a request of the list is set apart", "    if apart:\n", "    if False:\n"),
    ("the tables written though a level is not read", "        if not dry_run and m not in both:", "        if False:"),
    ("the tables written though a check fails", "    if not doc[\"all_checks_hold\"]:\n        return [P[\"NO_TABLE\"]",
     "    if False:\n        return [P[\"NO_TABLE\"]"),
    ("the estimated block goes to the measured file", "            private += [\"Estimated, not published (table A",
     "            out += [\"Estimated, not published (table A"),
    ("the rule's result goes to the measured file", "        private += [\"The rule that chooses",
     "        out += [\"The rule that chooses"),
    ("the dry-run line is not written", "    head = [FIRST_LINE] + ([DRY_RUN_LINE] if dry_run else []) + [\"\"]",
     "    head = [FIRST_LINE] + [\"\"]"),
    ("a file from another block is accepted",
     "            found = [(n, d) for n, d in found if d[\"block_folder\"] in with_blocks]\n", "            pass\n"),
    ("the p99 rounded down", "up_tenth(r[\"p99_tpot_ms\"]), up_tenth(r[\"p99_ttft_ms\"])",
     "down_tenth(r[\"p99_tpot_ms\"]), down_tenth(r[\"p99_ttft_ms\"])"),
    ("the mean per output token with one decimal", "| %s | %d | %s | %s | %s | %.2f | %s |", "| %s | %d | %s | %s | %s | %.1f | %s |"),
    ("the price with six decimals", "PRICE_DECIMALS = 7", "PRICE_DECIMALS = 6"),
    ("a type with fewer than 10 steps has no row", "        if not t[\"filled\"]:\n", "        if False:\n"),
    ("the heavier load comes first", "\"loads\": [settings[\"margin_loads\"][\"Lp\"], settings[\"margin_loads\"][\"L\"]]",
     "\"loads\": [settings[\"margin_loads\"][\"L\"], settings[\"margin_loads\"][\"Lp\"]]"),
    ("the last row's share is computed", "\"100%\" if last else pct(r[\"share_pct\"])", "pct(r[\"share_pct\"])"),
    ("a file of someone else is overwritten",
     "            if os.path.lexists(p) and (os.path.islink(p) or not own_file(p)):", "            if False:"),
    ("the program writes inside the run folder",
     "        if real == os.path.realpath(run_folder) or real.startswith(os.path.realpath(run_folder) + os.sep):",
     "        if False:"),
    ("the stop of the copy under nsys is not written", "    if doc.get(\"stop_after_window_s\") is not None:\n",
     "    if False:\n"),
    ("the set-apart count is not written under table A", "    if a[\"m\"] - a[\"kept\"]:\n        reasons = ",
     "    if False:\n        reasons = "),
    ("the reasons with no request of the list are written too",
     "for reason, n in sorted(a[\"set_apart_in_list\"].items()) if n)",
     "for reason, n in sorted(a[\"set_apart_in_list\"].items()))"),
    ("under table A, the list's count is written for the level's requests in no column",
     "n=count(sum(a[\"set_apart_in_level\"].values()))", "n=count(sum(a[\"set_apart_in_list\"].values()))"),
    ("the level's requests in no column are not written under table A",
     "    out += [P[\"A_LEVEL_APART\"].format(", "    [P[\"A_LEVEL_APART\"].format("),
    ("under table B, the list's count is written for the level's requests without lines",
     "n=count(b[\"without_lines_in_level\"])", "n=count(b[\"without_lines_in_list\"])"),
    ("the engine CPU note is not written under table B", "    if b[\"engine_cpu_beside\"][\"intervals\"]:\n",
     "    if False:\n"),
    ("under table B, the list's engine CPU intervals are written for every request",
     "    level = b[\"engine_cpu_in_level\"]\n", "    level = b[\"engine_cpu_beside\"]\n"),
    ("the time of the launch of the next step is not written",
     "    if not cpu[\"next_step_mixed\"] or cpu[\"next_step_launch_median_ms\"] is None:\n", "    if True:\n"),
    ("the launch's sentence gives the time of the intervals",
     "    return [P[\"A_CPU_LAUNCH\"].format(launch=ms(cpu[\"next_step_launch_ms\"], 1),",
     "    return [P[\"A_CPU_LAUNCH\"].format(launch=ms(cpu[\"next_step_mixed_ms\"], 1),"),
    ("a level sent again: everything is refused", "            if len(found) > 1:  # a level sent again",
     "            if False:  # a level sent again"),
    ("a level sent again: the first file is taken, not the level the comparison read",
     "                found = [(n, d) for n, d in again if [d[\"level\"]] == read_levels.get(m)]",
     "                found = again[:1]"),
    ("the mark of the copy under nsys is added to the title of table D, which says it",
     "n=count(doc[\"window\"][\"window_steps\"])), \"\",",
     "n=count(doc[\"window\"][\"window_steps\"])) + \" (\" + texts.D_MARK + \")\", \"\","),
    ("the title of table D gives the window's steps as the requests of its run",
     "requests=count(nsys_requests(run, doc.get(\"block_folder\")))", "requests=count(doc[\"window\"][\"window_steps\"])"),
    ("the requests of the warm-up are taken for the run under nsys", "if lv.get(\"role\") == \"fixed\"]",
     "if lv.get(\"role\") == \"warmup\"]"),
    ("the step type over 4,096 prompt tokens does not say what is over 4,096",
     "        elif t[\"bucket\"] == 4:\n", "        elif False:\n"),
    ("the README's note is not written in the private file", "            if rule.get(\"readme_note\"):\n",
     "            if False:\n"),
    ("the README's note goes to the measured file", "                private += [rule[\"readme_note\"], \"\"]",
     "                out += [rule[\"readme_note\"], \"\"]"),
    ("a level without a rate is written with the load in its place",
     "    if doc[\"rate_rps\"] is None:\n        raise Refusal(\"the level %s has no rate\" % doc[\"level\"])\n"
     "    rps = down_tenth(doc[\"rate_rps\"])\n", "    rps = \"%g (load)\" % doc[\"load_multiplier\"] if doc[\"rate_rps\"] is None "
     "else down_tenth(doc[\"rate_rps\"])\n"),
    ("the engine CPU intervals of the whole level are written for the gaps over 40 ms",
     "    level = a[\"engine_cpu_in_level\"][\"over_40_ms\"]\n", "    level = a[\"engine_cpu_in_level\"][\"all\"]\n"),
    ("the medians with one decimal", "ms(r[\"median_ms\"], 2)", "ms(r[\"median_ms\"], 1)"),
    ("nothing written without the kernel table", "    kernels = (read_json(kernels_path, \"kernel_table.py\") if "
     "os.path.isfile(kernels_path)\n               else {\"no_table_reason\": P[\"NSYS_MISSING\"]})",
     "    kernels = read_json(kernels_path, \"kernel_table.py\")"),
    ("the scope line is not written under table C", "    return out + [\"\", scope, \"\"]", "    return out + [\"\"]"),
    ("the two levels read though ab_check.py says they are not", "load.get(\"compared\") is True and ", ""),
    ("the two levels read though they share no rate", "load.get(\"rate_rps\") is not None and len(with_) == 1",
     "len(with_) == 1"),
    ("the two levels read with two rows without the step recorder", "            and len(without) == 1):",
     "            and len(without) >= 1):"),
    ("the two levels read when the level with the step recorder is not", "len(with_) == 1", "len(with_) <= 1"),
    ("the sentence under table E gives the level with the step recorder twice", "k1=count(x[\"over_tpot\"]), ",
     "k1=count(w[\"over_tpot\"]), "),
    ("the sentence under table E gives the level without the step recorder first", "            w, x = pair\n",
     "            x, w = pair\n"),
    ("the mean without the step recorder with one decimal", "t1=\"%.2f\" % x[\"mean_tpot_ms\"]), \"\"]",
     "t1=\"%.1f\" % x[\"mean_tpot_ms\"]), \"\"]"),
    ("nothing is said under table E when a level is not read",
     "            out += [P[\"NO_AB_SENTENCE\"].format(rps=rps, reason=P[\"AB_NOT_READ\"]), \"\"]\n", "            pass\n"),
    ("the heavier load's sentence comes first under table E",
     "    loads = sorted(ab[\"loads\"], key=lambda x: order.index(x[\"load_multiplier\"]))",
     "    loads = sorted(ab[\"loads\"], key=lambda x: -order.index(x[\"load_multiplier\"]))"),
]


def mutated(old, new):
    path = os.path.join(HERE, "write_tables.py")
    with open(path, encoding="utf-8") as f:
        src = f.read()
    assert src.count(old) == 1, "the planted defect's place is found %d times: %r" % (src.count(old), old[:60])
    mod = types.ModuleType("write_tables_planted")
    mod.__file__ = path
    exec(compile(src.replace(old, new), path, "exec"), mod.__dict__)
    return mod


def main(argv):
    if len(argv) != 1 or not os.path.isdir(argv[0]) or os.listdir(argv[0]):
        print("usage: python3 -I -B test_write_tables.py <empty scratch folder>")
        return 2
    suite(write_tables, os.path.join(argv[0], "base"))
    base = list(RESULTS)
    failed = [name for name, ok in base if not ok]
    held = {name for name, ok in base if ok}
    print("\nchecks: %d, failed: %d" % (len(base), len(failed)))
    missed = []
    for k, (label, old, new) in enumerate(PLANTS):
        del RESULTS[:]
        QUIET[0] = True
        try:
            suite(mutated(old, new), os.path.join(argv[0], "plant_%02d" % k))
            seen = [name for name, ok in RESULTS if not ok and name in held]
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
