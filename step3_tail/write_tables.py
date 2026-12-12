"""serve-ladder step3_tail: write_tables.py, the publishable output of step 3: tables A to E and the sentences under
them, what is measured only. What is estimated goes to a second file that is never published.

Usage: PYTHONDONTWRITEBYTECODE=1 python3 -I -B write_tables.py <run folder> <tables folder> <output folder> \
           [--prices <prices.json>] [--dry-run]
  run folder     the run's folder (settings.json, state.json, and the summary.json of its blocks);
  tables folder  the files the other programs wrote: gap_tables_<level>.json and gap_tables_<level>_estimated.json
                 for the levels of the block with the step recorder (gap_tables.py), ab_check.json (ab_check.py),
                 kernel_table.json (kernel_table.py) and, if there, remedies_rule.json (remedies_rule.py);
  prices.json    {"<run id>": {"usd": <what the container cost>}}: without it, the line "Machines:" is not written.
It writes tables.md (measured, publishable) and tables_private.md (the estimated block of table A and the result of
the rule that chooses the next step size) in the output folder, and overwrites only files that carry its own first
line. Exit code 0 when both are written; 2 when an input is missing or refused.

What is written, load by load (the load of the published figure first, then the load one step heavier):
- tables A, B and C of the level of the block with the step recorder, the measured sentence under table A, and the
  line that says where the run comes from (its requests);
- only when the level with the step recorder and the level without it are both read at that load (ab_check.json);
  otherwise the tables of that load are not written, and the reason is written in their place;
- the measured sentence only when no request of the list is set apart and its ratio has a value;
- under table A and under table B, always, the number of the level's requests that are in no column; under both, the
  number of the intervals of the row "engine CPU" with the fwd and the busy of their steps, outside the sum, and
  under table A the time the call that launched the next step took inside these intervals.
When a level was sent again, the block with the step recorder has two levels at one load: the tables come from the
level the comparison read; when it read none, the tables of that load are not written, and the rest is.
Then table D (the kernels, from the block under nsys), table E (the runs with and without the step recorder, and
under it, load by load, a sentence that gives their numbers side by side), and the lines of provenance. Without
kernel_table.json (the block under nsys did not run, or its report could not be read), table D is replaced by a line
that says so, and the rest is written. Every text comes from step3_texts.py, word for word, except two reasons that
gap_tables.py and kernel_table.py write and this program copies as they are; this program only fills the numbers.

The numbers as written: requests per second rounded down to the tenth; counts with the thousands' comma; the times of
tables A and B in ms, totals to the tenth, medians to the hundredth, shares to the tenth of a percent; the two base
rates of the measured sentence rounded up to the tenth of a percent (against the claim); its ratio rounded down to
the tenth (gap_tables.py); the means of table E per output token with two decimals, to the first token with one; the
99th percentiles rounded up to the tenth; the kernels' median times to the thousandth of a ms.

--dry-run: for a run without a block with the step recorder alone (a dry run, whose only block with the recorder is
the block under nsys): tables A to C are written from the files given, whatever the block and without the
comparison, and both files start with a line that says they are not for publication.
"""
import datetime
import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import step3_texts as texts  # noqa: E402

FIRST_LINE = "<!-- written by write_tables.py -->"
DRY_RUN_LINE = "DRY RUN: these tables do not come from a block with the step recorder alone. Not for publication."
PRICE_DECIMALS = 7
P = texts.PROPOSED


class Refusal(Exception):
    pass


def read_json(path, written_by=None):
    try:
        with open(path, encoding="utf-8") as f:
            doc = json.load(f)
    except (OSError, ValueError) as e:
        raise Refusal("%s cannot be read: %s" % (path, str(e)[:200]))
    if written_by and doc.get("written_by") != written_by:
        raise Refusal("%s was not written by %s" % (path, written_by))
    return doc


# ---------------------------------------------------------------------------------------------------------- numbers
def down_tenth(x):
    return "%.1f" % (math.floor(round(x / 0.1, 6)) * 0.1)


def up_tenth(x):
    return "{:,.1f}".format(math.ceil(round(x / 0.1, 6)) * 0.1)


def count(n):
    """A count with the thousands' comma; a median of counts that falls between two keeps its half."""
    return "{:,}".format(int(n)) if float(n) == int(n) else "{:,.1f}".format(n)


def ms(x, decimals):
    if x is None:
        return ""
    text = "{:,.{d}f}".format(x, d=decimals)
    return text[1:] if float(text.replace(",", "")) == 0 and text.startswith("-") else text


def pct(x):
    return "" if x is None else "%.1f%%" % x


# ---------------------------------------------------------------------------------------------------- the comparison
def side_by_side(load):
    """The row of the level with the step recorder and the row of the level without it, when ab_check.py read both
    at this load; None otherwise."""
    rows = load.get("rows") or []
    with_ = [r for r in rows if r["step_recorder"]]
    without = [r for r in rows if not r["step_recorder"]]
    if (load.get("compared") is True and load.get("rate_rps") is not None and len(with_) == 1
            and len(without) == 1):
        return with_[0], without[0]
    return None


# ----------------------------------------------------------------------------------------------------------- the run
def read_run(run):
    settings, state = read_json(os.path.join(run, "settings.json")), read_json(os.path.join(run, "state.json"))
    try:
        blocks = []
        for k, spec in enumerate(settings["schedule"]):
            setup = settings["setups"][spec["setup"]]
            blocks.append({"number": k, "folder": "block_%02d_%s" % (k, spec["setup"]), "kind": spec["kind"],
                           "recorder": setup["tail"] == "on", "nsys": bool(spec.get("nsys"))})
        return {"settings": settings, "state": state, "blocks": blocks, "run_id": state["run_id"],
                "loads": [settings["margin_loads"]["Lp"], settings["margin_loads"]["L"]]}
    except (KeyError, TypeError) as e:
        raise Refusal("the run's settings.json or state.json lacks %r" % (e,))


# -------------------------------------------------------------------------------------------------------- the tables
def table_lines(title, head, names, rows):
    """A title, a header and the rows of table A or B."""
    out = [title, "", head, "|" + "---|" * head.count("|", 1)]
    by_key = {r["key"]: r for r in rows}
    for key, name in names:
        r = by_key[key]
        last = key == names[-1][0]
        out.append("| %s | %s | %s | %s | %s | %s |" % (
            name, ms(r["total_ms"], 1), "100%" if last else pct(r["share_pct"]), ms(r["median_ms"], 2),
            ms(r["others_median_ms"][0], 2), ms(r["others_median_ms"][1], 2)))
    return out


def label(letter):
    return P["TABLE_LABEL"].format(letter=letter) + " "


def cpu_note(cpu):
    """The note of the row "engine CPU": its intervals, the fwd and the busy of their steps, outside the sum."""
    return P["CPU_NOTE"].format(n=count(cpu["intervals"]), fwd=ms(cpu["fwd_ms"], 1), busy=ms(cpu["busy_ms"], 1))


def launch_note(cpu):
    """The time the call that launched the next step took inside the intervals of the row "engine CPU" whose next
    step is a mixed step: one sentence, or nothing when there is no such interval."""
    if not cpu["next_step_mixed"] or cpu["next_step_launch_median_ms"] is None:
        return []
    return [P["A_CPU_LAUNCH"].format(launch=ms(cpu["next_step_launch_ms"], 1),
                                     median=ms(cpu["next_step_launch_median_ms"], 2))]


def apart_reason(reason):
    if reason not in P["APART_REASONS"]:
        raise Refusal("no text for the reason a request is set apart: %s" % reason)
    return P["APART_REASONS"][reason]


def sentence_lines(doc):
    """The measured sentence and its line, or the reason there is none."""
    n, a = doc["sentence"], doc["table_a"]
    apart = a["m"] - a["kept"]
    if apart:
        return [P["NO_SENTENCE"].format(reason=P["NO_SENTENCE_APART"].format(n=apart, m=a["m"]))]
    if n["x_rounded_down"] is None:
        return [P["NO_SENTENCE"].format(reason=P["NO_X"])]
    return [texts.SENTENCE.format(a=n["a"], m=n["m"], b=up_tenth(n["b_pct"]), c=up_tenth(n["c_pct"]),
                                  x="%.1f" % n["x_rounded_down"]), "",
            texts.SENTENCE_LINE.format(p=count(n["p"]), q=count(n["q"]), r=count(n["r"]), s=n["s"], a=n["a"])]


def level_tables(doc):
    """Tables A, B and C of one level, with what is written under them."""
    if doc["rate_rps"] is None:
        raise Refusal("the level %s has no rate" % doc["level"])
    rps = down_tenth(doc["rate_rps"])
    scope = texts.SCOPE.format(requests=count(doc["requests"]))
    if not doc["all_checks_hold"]:
        return [P["NO_TABLE"].format(reason=doc["no_table_reason"]), ""]
    a, b = doc["table_a"], doc["table_b"]
    out = table_lines(label("A") + texts.A_TITLE.format(rps=rps, m=a["m"], n40=a["n40"]), texts.A_HEAD, texts.A_ROWS,
                      a["rows"]) + [""] + sentence_lines(doc) + [""]
    states = a["prep_by_launch_state_ms"]
    out += [P["A_PREP_STATES"].format(total=ms(sum(states.values()), 1), bottleneck=ms(states["gpu_bottleneck"], 1),
                                      empty=ms(states["stream_empty"], 1), other=ms(states["other"], 1)), ""]
    cpu = a["engine_cpu_beside"]
    if cpu["intervals"]:
        out += [" ".join([cpu_note(cpu), P["A_CPU_NEXT"].format(k=count(cpu["next_step_mixed"]),
                                                                ms=ms(cpu["next_step_mixed_ms"], 1))]
                         + launch_note(cpu)), ""]
    level = a["engine_cpu_in_level"]["over_40_ms"]
    out += [" ".join([P["A_CPU_LEVEL"].format(n40=count(a["gaps"]["over_40_ms"]), n=count(level["intervals"]),
                                              k=count(level["next_step_mixed"]),
                                              ms=ms(level["next_step_mixed_ms"], 1))] + launch_note(level)), ""]
    out += [P["A_LEVEL_APART"].format(n=count(sum(a["set_apart_in_level"].values())), requests=count(doc["requests"])),
            ""]
    if a["m"] - a["kept"]:
        reasons = "; ".join(P["APART_REASON"].format(reason=apart_reason(reason), n=count(n))
                            for reason, n in sorted(a["set_apart_in_list"].items()) if n)
        out += [P["A_SET_APART"].format(n=a["m"] - a["kept"], m=a["m"], reasons=reasons), ""]
    out += [scope, ""]
    out += table_lines(label("B") + texts.B_TITLE.format(rps=rps, m=b["m"], n450=b["n450"]), texts.B_HEAD,
                       texts.B_ROWS, b["rows"]) + ["", texts.B_UNDER, ""]
    if b["engine_cpu_beside"]["intervals"]:
        out += [cpu_note(b["engine_cpu_beside"]), ""]
    level = b["engine_cpu_in_level"]
    out += [P["B_CPU_LEVEL"].format(n=count(level["intervals"]), fwd=ms(level["fwd_ms"], 1),
                                    busy=ms(level["busy_ms"], 1)), "",
            P["B_LEVEL_APART"].format(n=count(b["without_lines_in_level"]), requests=count(b["requests_of_level"])),
            ""]
    if b["m"] - b["kept"]:
        out += [P["B_SET_APART"].format(n=b["m"] - b["kept"], m=b["m"]), ""]
    if b["way_back_negative"]:
        out += [P["B_BACK_NEGATIVE"].format(n=b["way_back_negative"]), ""]
    out += [scope, ""]
    out += [label("C") + P["C_TITLE"].format(rps=rps), "", texts.C_HEAD, "|" + "---|" * 7]
    c = doc["table_c"]
    if len(c["decode_buckets"]) != len(texts.C_ANSWERS) or len(c["prefill_buckets"]) != len(texts.C_PROMPT_TOKENS):
        raise Refusal("the step types of %s are not cut as table C is" % doc["level"])
    for row, answers in zip(c["rows"], texts.C_ANSWERS):
        for bucket, tokens in zip(c["prefill_buckets"], texts.C_PROMPT_TOKENS):
            cell = row["cells"][bucket]
            if cell["n"]:
                out.append("| %s | %s | %s | %s | %s | %s | %s |" % (
                    answers, tokens, ms(cell["p50_ms"], 2), ms(cell["p95_ms"], 2), ms(cell["fwd_p50_ms"], 2),
                    ms(cell["fwd_p95_ms"], 2), count(cell["n"])))
    return out + ["", scope, ""]


def nsys_requests(run, block_folder):
    """The requests of the level of the block under nsys (its only level of role "fixed")."""
    summary = read_json(os.path.join(run["folder"], str(block_folder), "summary.json"))
    try:
        fixed = [lv["num_prompts"] for lv in summary["steps"]["levels"] if lv.get("role") == "fixed"]
    except (KeyError, TypeError) as e:
        raise Refusal("the levels of the block under nsys cannot be read: %r" % (e,))
    if len(fixed) != 1:
        raise Refusal("the block under nsys has %d levels of role fixed" % len(fixed))
    return fixed[0]


def table_d(run, doc):
    if "types" not in doc:
        return [P["NO_TABLE_D"].format(reason=doc.get("no_table_reason")), ""]
    out = [label("D") + texts.D_TITLE.format(requests=count(nsys_requests(run, doc.get("block_folder"))),
                                             n=count(doc["window"]["window_steps"])), "",
           texts.D_HEAD, "|" + "---|" * 5]
    for t in doc["types"]:
        if t["type"] == "decode_only":
            name = P["D_DECODE_ONLY"]
        elif t["bucket"] <= 3:
            name = P["D_MIXED"].format(bucket=texts.C_PROMPT_TOKENS[1 + t["bucket"]])
        elif t["bucket"] == 4:
            name = P["D_MIXED_OVER"]
        else:
            name = P["D_MIXED_NO_GRAPH"].format(bucket=texts.C_PROMPT_TOKENS[1 + t["bucket"]])
        if not t["filled"]:
            out.append("| %s | %s | %s | | |" % (name, count(t["steps"]), texts.D_FEWER))
        for k in t["kernels"]:
            out.append("| %s | %s | %s | %s | %s |" % (name, count(t["steps"]), k["kernel"].replace("|", "\\|"),
                                                        ms(k["median_ms"], 3), pct(k["share_pct"])))
    out.append("")
    if doc.get("stop_after_window_s") is not None:
        out += [texts.NSYS_LIMIT.format(stop_s="%.1f" % doc["stop_after_window_s"]), ""]
    return out


def table_e(ab, order):
    out = [label("E") + P["E_TITLE"], "", texts.E_HEAD, "|" + "---|" * 10]
    loads = sorted(ab["loads"], key=lambda x: order.index(x["load_multiplier"]))
    for load in loads:
        for r in load["rows"]:
            out.append("| %s | %d | %s | %s | %s | %.2f | %s | %s | %s | %s |" % (
                down_tenth(r["rate_rps"]), r["block"], P["E_YES"] if r["step_recorder"] else P["E_NO"],
                count(r["over_tpot"]), count(r["over_ttft"]), r["mean_tpot_ms"], "{:,.1f}".format(r["mean_ttft_ms"]),
                up_tenth(r["p99_tpot_ms"]), up_tenth(r["p99_ttft_ms"]), count(r["gaps_over_40_ms"])))
    out.append("")
    for load in loads:
        pair = side_by_side(load)
        if pair:
            w, x = pair
            out += [texts.AB.format(rps=down_tenth(load["rate_rps"]), k=count(w["over_tpot"]),
                                    k1=count(x["over_tpot"]), t="%.2f" % w["mean_tpot_ms"],
                                    t1="%.2f" % x["mean_tpot_ms"]), ""]
        else:
            rps = "%g (load)" % load["load_multiplier"] if load["rate_rps"] is None else down_tenth(load["rate_rps"])
            out += [P["NO_AB_SENTENCE"].format(rps=rps, reason=P["AB_NOT_READ"]), ""]
    return out


def provenance(run, prices, block_folder):
    out = []
    state, settings = run["state"], run["settings"]
    if prices is not None:
        try:
            f = "%Y-%m-%d %H:%M:%S"
            if len(state["containers"]) != 1:
                raise Refusal("the run was started again: its price per second cannot be read")
            seconds = (datetime.datetime.strptime(state["end"], f) - datetime.datetime.strptime(
                state["containers"][0]["start"], f)).total_seconds()
            price = round(prices[run["run_id"]]["usd"] / seconds, PRICE_DECIMALS)
        except (KeyError, TypeError, ValueError, ZeroDivisionError) as e:
            raise Refusal("the price per second cannot be computed: %r" % (e,))
        out += [texts.MACHINES.format(run_id=run["run_id"], price="%.*f" % (PRICE_DECIMALS, price)), ""]
    summary = read_json(os.path.join(run["folder"], block_folder, "summary.json"))
    try:
        out += [texts.VERSIONS.format(vllm=summary["tail"]["versions"]["vllm"], router=state["router_version"],
                                      trace=settings["trace_md5"][:8], texts=settings["texts"]["meta"]["md5"][:8]), ""]
    except (KeyError, TypeError) as e:
        raise Refusal("the versions cannot be read: %r" % (e,))
    return out


# --------------------------------------------------------------------------------------------------------- the output
def compose(run, tables, prices, dry_run):
    """(the measured text, the private text)."""
    gaps = {}
    for name in sorted(os.listdir(tables)):
        if name.startswith("gap_tables_") and name.endswith(".json") and not name.endswith("_estimated.json"):
            doc = read_json(os.path.join(tables, name), "gap_tables.py")
            gaps.setdefault(doc.get("load_multiplier"), []).append((name, doc))
    ab = read_json(os.path.join(tables, "ab_check.json"), "ab_check.py")
    kernels_path = os.path.join(tables, "kernel_table.json")
    # without the kernel table (the block under nsys did not run, or its report could not be read): table D is
    # replaced by a line that says so, and the rest is written
    kernels = (read_json(kernels_path, "kernel_table.py") if os.path.isfile(kernels_path)
               else {"no_table_reason": P["NSYS_MISSING"]})
    with_blocks = [b["folder"] for b in run["blocks"] if b["recorder"] and not b["nsys"] and b["kind"] == "margin"]
    # the loads where the level with the step recorder and the level without it are both read
    both = {x["load_multiplier"] for x in ab["loads"] if side_by_side(x)}
    # the level of the block with the step recorder that the comparison read, per load
    read_levels = {x["load_multiplier"]: [r["level"] for r in x["rows"] if r["step_recorder"]] for x in ab["loads"]}
    head = [FIRST_LINE] + ([DRY_RUN_LINE] if dry_run else []) + [""]
    out, private, version_block = list(head), list(head), None
    for m in run["loads"]:
        found = gaps.get(m, [])
        if not dry_run:
            found = [(n, d) for n, d in found if d["block_folder"] in with_blocks]
            if len(found) > 1:  # a level sent again: the tables come from the level the comparison read
                again = found
                found = [(n, d) for n, d in again if [d["level"]] == read_levels.get(m)]
                if not found:  # it read none of them: no table at this load, and the rest is written
                    first = again[0][1]
                    rps = down_tenth(first["rate_rps"]) if first["rate_rps"] else "%g (load)" % m
                    out += [P["NO_TABLE"].format(reason="%s (%s requests/s)" % (P["AB_NOT_READ"], rps)), ""]
                    version_block = version_block or first["block_folder"]
                    continue
        if len(found) != 1:
            if dry_run and not found:
                continue
            raise Refusal("%d files of gap_tables.py for the load %g of the block with the step recorder" % (
                len(found), m))
        name, doc = found[0]
        version_block = version_block or doc["block_folder"]
        if not dry_run and m not in both:
            rps = down_tenth(doc["rate_rps"]) if doc["rate_rps"] else "%g (load)" % m
            out += [P["NO_TABLE"].format(reason="%s (%s requests/s)" % (P["AB_NOT_READ"], rps)), ""]
            continue
        out += level_tables(doc)
        est = read_json(os.path.join(tables, name[:-5] + "_estimated.json"), "gap_tables.py")
        block = est.get("estimated_block")
        if block:
            total = block["fwd_line_total_ms"]
            private += ["Estimated, not published (table A at %s requests/s, level %s)" % (
                down_tenth(doc["rate_rps"]), doc["level"]), "", "| estimated, not published | total (ms) | share of "
                "the gaps' fwd |", "|---|---|---|"]
            names = {"other_prompt_reading": "other requests' prompt reading: fwd beyond the reference step",
                     "answers_own_work": "the answers' own work: the reference step"}
            private += ["| %s | %s | %s |" % (names[r["key"]], ms(r["total_ms"], 1), pct(r["share_of_fwd_pct"]))
                        for r in block["rows"]]
            private += ["", block["note"], "", "(the fwd row of table A: %s ms)" % ms(total, 1), ""]
    if version_block is None:
        raise Refusal("no file of gap_tables.py for a load of the run")
    out += table_d(run, kernels) + table_e(ab, run["loads"]) + provenance(run, prices, version_block)
    rule_path = os.path.join(tables, "remedies_rule.json")
    if os.path.isfile(rule_path):
        rule = read_json(rule_path, "remedies_rule.py")
        private += ["The rule that chooses the next step size (remedies_rule.py)", ""]
        if rule["applied"]:
            n = rule["numbers"]
            private += ["%s: A = %d of %d, B = %.3f, x = %s; first size %d%s." % (
                rule["case"], n["a"], n["m"], n["B"], n["x"], rule["first_size"],
                " (no size holds)" if rule["no_size_holds"] else ""), "", rule["readme_sentence"], ""]
            if rule.get("readme_note"):
                private += [rule["readme_note"], ""]
        else:
            private += ["Not applied: %s." % rule["not_applied_reason"], ""]
    return "\n".join(out).rstrip("\n") + "\n", "\n".join(private).rstrip("\n") + "\n"


def own_file(path):
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            return f.readline().rstrip("\n") == FIRST_LINE
    except OSError:
        return False


def main(argv):
    args, prices_path, dry_run = [], None, False
    it = iter(argv)
    for a in it:
        if a == "--prices":
            prices_path = next(it, None)
        elif a == "--dry-run":
            dry_run = True
        else:
            args.append(a)
    if len(args) != 3 or any(a.startswith("--") for a in args) or (prices_path is None and "--prices" in argv):
        print("usage: python3 -I -B write_tables.py <run folder> <tables folder> <output folder> [--prices "
              "<prices.json>] [--dry-run]")
        return 2
    run_folder, tables, out = args
    paths = [os.path.join(out, "tables.md"), os.path.join(out, "tables_private.md")]
    try:
        if not all(os.path.isdir(x) for x in args):
            raise Refusal("the run folder, the tables folder and the output folder must exist")
        real = os.path.realpath(out)
        if real == os.path.realpath(run_folder) or real.startswith(os.path.realpath(run_folder) + os.sep):
            raise Refusal("the output folder must be outside the run folder")
        for p in paths:
            if os.path.lexists(p) and (os.path.islink(p) or not own_file(p)):
                raise Refusal("%s was not written by this program" % p)
        run = read_run(run_folder)
        run["folder"] = run_folder
        prices = read_json(prices_path) if prices_path else None
        measured, private = compose(run, tables, prices, dry_run)
    except Refusal as e:
        print("write_tables.py: nothing written: %s" % e)
        return 2
    for p, text in zip(paths, (measured, private)):
        with open(p, "w", encoding="utf-8") as f:
            f.write(text)
    print("written: tables.md (%d lines), tables_private.md (%d lines)" % (measured.count("\n"), private.count("\n")))
    print("exit code 0")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
