"""serve-ladder step4_remedies: summarize_remedies.py, the tables and sentences of step 4, computed from the run
folders of its machines; never typed by hand.

It reads each machine with the frozen reading (reading4/rules.py), ranks the remedies and confirms the winner with the
frozen ranking (reading4/rank_remedies.py), and fills the sentences fixed before the runs (fixed_texts.json, the
English texts of the frozen file, taken out of it by program). It refuses a machine whose reading does not agree with
what its container decided, or that has something left to decide by hand.

For each setup, in the order given: the sentence of its rate on one machine, beside step 2's machine 1 by the same
rule; its margin runs by load; every run that counts in its figure, with its server start, the lag of its client's
sends and its notes. Then the winner: its sentence with its cost (the price per second of each of its two machines x
10^6 / the tokens per second of a run, the highest over every run at the published load on both machines, rounded up
to the cent), its margin runs on both machines, the load one step heavier, step 2's
published figure beside it, and the machines with their prices.

Usage: PYTHONDONTWRITEBYTECODE=1 python3 -I -B summarize_remedies.py <fixed_texts.json> <prices.json>
           <step 2's published output> <step 2's machine 1> <name>=<run folder> [...] [--also <run folder> ...]
           --second <run folder of the winner's second machine>
           [--size <run folder of the block that measures the chunk size>]
  <name>: chunks, routing, mtp or split (rank_remedies.py); --also: a remedy's machine that is described but not
  ranked; prices.json: {"<run_id>": {"usd": <the container's bill>}} for the winner's two machines.
The result files hold the model's answers (generated_texts): rules.load_result drops that field, never printed here.
"""
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "reading4"))
import rules  # noqa: E402  (the frozen reading of a machine)
import rank_remedies as rank  # noqa: E402  (the frozen ranking and confirmation)
import chunk_size  # noqa: E402  (the frozen reading of the chunk size and of the two numbers of step 3's rule)
import inquiry  # noqa: E402  (the frozen reading of a block that ran with the step recorder)

sc, search = rules.sc, rules.search  # step 2's summarize_cost.py and search.py, as the frozen reading imports them
MARGIN_ROLES = ("margin", "exit")  # the roles of the runs the tables by load read (step 2's)
KIND_WORD = {"search": "search", "search4": "search", "margin": "margin", "exit": "exit"}
LATE, FROZEN, GUARD = "late client", "freeze", "guard"  # what a level not judged says of itself (rules.py's why_not)
P1_STEP2 = re.compile(r"^- nvidia-nvfp4-2x1 sustains ([0-9.]+) requests/s within the SLO under the early-stopping rule "
                      r"\(p99 TTFT <= 450 ms, p99 TPOT <= 40 ms\), at \$([0-9.]+) per million tokens, input and output "
                      r"\(\$([0-9.]+) per million output tokens\)\.$")


class Refused(Exception):
    pass


def setup_of(machine):
    setups = {b["setup"] for b in machine["blocks"] if b["kind"] in rules.RATE_KINDS and b["status"] == "done"}
    if len(setups) != 1:
        raise Refused("%s: its blocks that count do not have one setup (%s)" % (machine["run_id"], sorted(setups)))
    return setups.pop()


def block_names(machine):
    """{place of a block: its public name}: its kind and its rank among the blocks of that kind in the schedule."""
    names, seen = {}, {}
    for b in machine["blocks"]:
        word = KIND_WORD.get(b["kind"], b["kind"])
        seen[word] = seen.get(word, 0) + 1
        names[b["block"]] = "%s %d" % (word, seen[word])
    return names


def rate_at(machine, m):
    """The rate of a load, as step 2 writes it: the requests of a run over its planned seconds, rounded down."""
    rates = {round(r["rate"], 9) for r in machine["runs"] if r["m"] == m}
    if len({sc.down(x) for x in rates}) != 1:
        raise Refused("%s: no run at m = %g, or runs of different rates (%s)" % (machine["run_id"], m, sorted(rates)))
    return sc.down(rates.pop())


def usable(machine):
    if not machine["agrees"]:
        raise Refused("%s: its reading does not agree with its container: %s" % (machine["run_id"],
                                                                                 machine["findings"]))
    if machine["decisions"]:
        raise Refused("%s: to decide by hand first: %s" % (machine["run_id"], machine["decisions"]))
    return machine


def charge(texts, machine, reference):
    f = machine["f_r"]
    key = {"ok": "remedy.load", "at_least": "remedy.load.at_least"}.get(f["status"])
    if key is None or f["m"] is None:
        raise Refused("%s: no rate by the rate rule (%s): its sentence is not written here" % (machine["run_id"],
                                                                                              f["status"]))
    return texts[key][0].format(setup=setup_of(machine), rate="%.1f" % rate_at(machine, f["m"]),
                                rate_ref="%.1f" % rate_at(reference, reference["f_r"]["m"]))


def by_load(texts, machines):
    """The table of the margin runs by load, over the machines given (one, or the winner's two), in their order."""
    out = [texts["table.loads"][0], "|" + "---|" * 7]
    runs = [(k, r) for k, mc in enumerate(machines, start=1) for r in mc["runs"] if r["role"] in MARGIN_ROLES]
    for m in sorted({r["m"] for _, r in runs}):
        at = [(k, r) for k, r in runs if r["m"] == m]
        out.append("| %g | %.1f | %d | %d | %s | %s | %s |" % (
            m, rate_at(machines[at[0][0] - 1], m), sum(1 for _, r in at if r["holds"]), len(at),
            sc.span(min(r["over_tpot"] for _, r in at), max(r["over_tpot"] for _, r in at)),
            sc.span(min(r["over_ttft"] for _, r in at), max(r["over_ttft"] for _, r in at)),
            ", ".join(str(k) for k in sorted({k for k, _ in at}))))
    return out


def notes_of(texts, machine, run, chosen_with):
    marks, card = texts["runs.marks"], run["card"]
    out = []
    if card["run_again"]:
        before = [lv for lv in machine["levels"] if lv["block"] == run["block"] and lv["kind"] == "long"
                  and lv["m"] == run["m"] and not lv["counted"] and lv["name"] < run["name"]]
        why = str(before[-1]["why_not"]) if before else ""
        if LATE in why:
            out.append(marks[2])
        elif GUARD in why:
            out.append(marks[3])
        elif FROZEN in why and "read" in why:
            out.append(marks[1])
        elif FROZEN in why:
            out.append(marks[0])
        else:
            raise Refused("%s block %d %s: run again, and the reason of its first attempt is not known (%r)" % (
                machine["run_id"], run["block"], run["name"], why))
    if card["after_run_again"]:
        out.append(marks[4])
    if chosen_with:
        out.append(marks[5])
    return "; ".join(out)


def every_run(texts, machines, chosen_with=()):
    """The table of every run that counts, over the machines given; chosen_with: the machines (by their place, from
    1) whose runs were used to choose the setup."""
    out = [texts["runs.header"][0], "|" + "---|" * 10]
    for k, mc in enumerate(machines, start=1):
        names = block_names(mc)
        lag = {(lv["block"], lv["name"]): lv["lag_ms"] for lv in mc["levels"]}
        for r in sorted(mc["runs"], key=lambda r: (r["block"], r["name"])):
            lg = lag[(r["block"], r["name"])]
            out.append("| %d | %s | %g | %.1f | %s | %s | %s | %d | %.1f, %.1f | %s |" % (
                k, names[r["block"]], r["m"], sc.down(r["rate"]), "yes" if r["holds"] else "no",
                "{:,}".format(r["over_tpot"]), "{:,}".format(r["over_ttft"]), r["card"]["start_rank"],
                sc.up(lg["p99"], 0.1), sc.up(lg["max"], 0.1), notes_of(texts, mc, r, k in chosen_with)))
    return out


def block_folder(machine, block):
    setup = [b["setup"] for b in machine["blocks"] if b["block"] == block][0]
    return os.path.join(machine["folder"], "block_%02d_%s" % (block, setup))


def result_of(machine, run):
    path = os.path.join(block_folder(machine, run["block"]), run["name"] + ".json")
    return sc.client_times(rules.load_result(path, path))


def times_per_token(res):
    """The times per output token of a run's requests, in seconds (step 2's definition)."""
    return [(lat - ft) / (n - 1) for lat, ft, n in zip(res["latencies"], res["ttfts"], res["output_lens"]) if n > 1]


def rule_sentence(texts, machines):
    """Under the table of runs: what the early-stopping rule allows the runs of that table (step 2's sentence and
    step 2's rule for its end: the failed runs are named only when each had its p99 time per output token under
    40 ms and no more requests over 450 ms to the first token than allowed). Returns (sentence or None, note)."""
    runs = [(mc, r) for mc in machines for r in mc["runs"]]
    sizes = {}
    for _, r in runs:
        sizes.setdefault(r["m"], []).append(r["completed"])
    allowed = {search.mlperf_max_over(n) for ns in sizes.values() for n in ns}
    if len(allowed) != 1:
        return None, "no sentence under the table of runs: its runs are allowed different numbers (%s)" % sorted(allowed)
    allowed = allowed.pop()
    main = machines[0]["f_r"]["m"]
    rate = {m: rate_at([mc for mc, r in runs if r["m"] == m][0], m) for m in sizes}
    n = sc.span(min(sizes[main]), max(sizes[main]))
    others = "; ".join(sc.RULE_OTHER.format(n=sc.span(min(sizes[m]), max(sizes[m])), rate="%.1f" % rate[m])
                       for m in sorted(sizes, reverse=True) if m != main and sc.span(min(sizes[m]), max(sizes[m])) != n)
    share = 100.0 * allowed / min(sizes[main])
    failed = [(mc, r) for mc, r in runs if r["holds"] is False]
    plain = [(mc, r) for mc, r in failed if r["over_ttft"] <= allowed
             and 1000 * sc.percentile(times_per_token(result_of(mc, r)), 99) < rules.SLO["tpot"]]
    tail, note = "", None
    if failed and len(plain) == len(failed):
        overs = sc.and_list(["{:,}".format(r["over_tpot"]) for _, r in failed])
        rates = sc.and_list(["%.1f" % rate[m] for m in sorted({r["m"] for _, r in failed}, reverse=True)])
        tail = (sc.RULE_FAILED_ONE.format(rate=rates, overs=overs) if len(failed) == 1 else
                sc.RULE_FAILED.format(count=sc.K_WORDS.get(len(failed), len(failed)), rate=rates, overs=overs))
    elif failed:
        note = ("%s: the sentence under its table of runs says the rule only (%d failed runs, %d of them under 40 ms "
                "per output token at their p99 with no more requests over 450 ms than allowed)" % (
                    machines[0]["run_id"], len(failed), len(plain)))
    return texts["sub_runs.sentence"][0].format(n=n, others=" (%s)" % others if others else "", allowed=allowed,
                                                   share="{:.3g}".format(share), pct="%.1f" % (100.0 - share),
                                                   failed=tail), note


def summary_levels(machine, block):
    path = os.path.join(block_folder(machine, block), "summary.json")
    return {lv["name"]: lv for lv in json.load(open(path, encoding="utf-8"))["steps"]["levels"]}


def freeze_lines(texts, machine):
    """(lines under the table of runs, number of frozen runs that were run again): a first attempt that was frozen or
    that the rule could not read, and a run that counts with a stop of the engine alone."""
    out, frozen, setup, names = [], 0, setup_of(machine), block_names(machine)
    for r in sorted(machine["runs"], key=lambda r: (r["block"], r["name"])):
        fields = {"setup": setup, "block": names[r["block"]], "rate": "%.1f" % sc.down(r["rate"])}
        recorded = summary_levels(machine, r["block"])
        if r["card"]["run_again"]:
            before = [lv for lv in machine["levels"] if lv["block"] == r["block"] and lv["kind"] == "long"
                      and lv["m"] == r["m"] and not lv["counted"] and lv["name"] < r["name"]]
            first = recorded[before[-1]["name"]] if before else {}
            fz = first.get("freeze") or {}
            if first.get("not_judged") == FROZEN and fz.get("verdict") == "FREEZE" \
                    and not all(isinstance(fz.get(k), (int, float)) for k in ("C_ms", "E", "F_ms")):
                raise Refused("%s, block %d: the record of the frozen attempt lacks its three numbers"
                              % (machine["run_id"], r["block"]))
            if first.get("not_judged") == FROZEN and fz.get("verdict") == "FREEZE":
                frozen += 1
                out.append(texts["freeze.level"][0].format(c_ms="%.1f" % sc.down(fz["C_ms"]), e=fz["E"],
                                                         f_ms="%.1f" % sc.down(fz["F_ms"]), **fields))
            elif first.get("not_judged") == FROZEN:
                out.append(texts["freeze.unreadable"][0].format(**fields))
        fz = recorded[r["name"]].get("freeze") or {}
        if fz.get("verdict") == "ENGINE_ONLY_STOP" and not isinstance(fz.get("C_ms"), (int, float)):
            raise Refused("%s, block %d: the record of the engine's stop lacks its silence" % (machine["run_id"],
                                                                                              r["block"]))
        if fz.get("verdict") == "ENGINE_ONLY_STOP":
            out.append(texts["freeze.engine"][0].format(c_ms="%.1f" % sc.down(fz["C_ms"]), **fields))
    if frozen >= 2:
        out.append(texts["freeze.two"][0].format(n=frozen))
    return out, frozen


def first_start_note(texts, reference):
    """The note written beside a first server start put beside restarts: step 2's machine 1 at its pair's first load,
    start by start."""
    m = rules.STEP2_PAIR[0]
    at = sorted((r for r in reference["runs"] if r["m"] == m), key=lambda r: r["card"]["start_rank"])
    ranks = [r["card"]["start_rank"] for r in at]
    if ranks != [1, 2, 3, 4, 5, 6]:
        raise Refused("step 2's machine 1 does not have six server starts with a run at m = %g each (%s)" % (m, ranks))
    if (at[0]["card"]["set_md5"], at[0]["card"]["origin_place"]) == (at[1]["card"]["set_md5"],
                                                                      at[1]["card"]["origin_place"]):
        raise Refused("step 2's machine 1: the run of its first start has the set and the place of the others")
    t = [1000 * sum(x) / len(x) for x in (times_per_token(result_of(reference, r)) for r in at)]
    k = [r["over_tpot"] for r in at]
    return texts["first_start.sentence"][0].format(
        rps="%.1f" % sc.down(at[0]["rate"]), t1="%.2f" % t[0], t2="%.2f" % t[1], t_lo="%.2f" % min(t[2:]),
        t_hi="%.2f" % max(t[2:]), k1=k[0], k2=k[1], k_lo=min(k[2:]), k_hi=max(k[2:]))


def beside(texts, machines, reference):
    """The runs of a setup beside those of step 2's machine 1, load by load, where step 2's machine 1 has margin runs
    at that load: a row when the frozen program of the same inputs accepts every run of the group side by side, its
    refusal in words otherwise. Returns (lines, a first start is put beside restarts)."""
    setup = setup_of(machines[0])
    words = dict(zip([what for what, _ in rules.me.COMPARED], texts["side.refusal"][2:]))
    rows, refusals, first_start = [], [], False
    ref_runs = sorted((r for r in reference["runs"] if r["role"] in MARGIN_ROLES), key=lambda r: r["block"])
    for m in sorted({r["m"] for mc in machines for r in mc["runs"]} & {r["m"] for r in ref_runs}):
        ref_at = [r for r in ref_runs if r["m"] == m]
        groups = [(texts["side.rows"][1 if k else 0], mc, [r for r in mc["runs"] if r["m"] == m
                                                             and r["role"] in MARGIN_ROLES])
                  for k, mc in enumerate(machines)]
        groups += [(texts["side.rows"][2], mc, [r for r in mc["runs"] if r["m"] == m and r["role"] == "search"])
                   for mc in machines]
        for label, mc, group in groups:
            if not group:
                continue
            group = sorted(group, key=lambda r: (r["block"], r["name"]))
            cards = [r["card"] for r in group + ref_at]
            bad = [rules.me.unusable(c) for c in cards if rules.me.unusable(c)]
            if bad:
                raise Refused("%s at m = %g: a run cannot be compared at all (%s)" % (mc["run_id"], m, bad[0]))
            diff = [what for what, key in rules.me.COMPARED if len({c[key] for c in cards}) != 1]
            if diff:
                refusals.append(texts["side.refusal"][0].format(setup=setup, rate="%.1f" % rate_at(mc, m),
                                                              diff=", ".join(words[w] for w in diff)))
                continue
            notes = rules.me.side_by_side(cards)
            first_start = first_start or any(rules.me.FIRST_START_NOTE in n for n in notes)
            rows.append("| %s | %g | %.1f | %s | %s | %s | %s |" % (
                label, m, rate_at(mc, m), ", ".join(str(r["over_tpot"]) for r in group),
                ", ".join(str(r["over_ttft"]) for r in group), ", ".join(str(r["over_tpot"]) for r in ref_at),
                ", ".join(str(r["over_ttft"]) for r in ref_at)))
    out = []
    if rows:
        out += [texts["side.title"][0].format(setup=setup), "",
                texts["side.header"][0].format(setup=setup), "|" + "---|" * 7] + rows + [""]
    out += ["- " + x for x in refusals]
    if first_start:
        out += ["- " + first_start_note(texts, reference)]
    return out + ([""] if refusals or first_start else []), first_start


def versions_line(texts, machines):
    """vLLM's version (its servers' logs), the router's, the trace and the text sets, the same for every machine."""
    seen = set()
    for mc in machines:
        state = json.load(open(os.path.join(mc["folder"], "state.json"), encoding="utf-8"))
        vllm = set()
        for b in mc["blocks"]:
            folder = block_folder(mc, b["block"])
            if b["status"] != "done" or b["kind"] not in rules.RATE_KINDS:
                continue
            copied = json.load(open(os.path.join(folder, "summary.json"), encoding="utf-8")).get("vllm")
            vllm |= set(copied or [])  # a publishable copy names the version there, and holds no log
            for name in sorted(os.listdir(folder)):
                if sc.SERVER_LOG.match(name):
                    with open(os.path.join(folder, name), encoding="utf-8", errors="replace") as f:
                        vllm |= set(sc.VLLM.findall(f.read()))
        seen.add((tuple(sorted(vllm)), state.get("router_version"), mc["trace_md5"],
                  state["containers"][0]["inputs"]["texts"]["meta.json"]))
    if len(seen) != 1 or len(list(seen)[0][0]) != 1:
        raise Refused("the machines do not name one vLLM, one router, one trace and one set of texts: %s" % sorted(seen))
    vllm, router, trace, meta = seen.pop()
    return texts["provenance.versions"][0].format(vllm=vllm[0], router=router, trace=trace[:8], texts=meta[:8])


def recorder_levels(machine):
    """(the machine's one finished block with the step recorder, its counted long levels, heaviest load last)."""
    blocks = [b for b in machine["blocks"] if b["kind"] == "inquiry" and b["status"] == "done"]
    if len(blocks) != 1:
        raise Refused("%s: one finished block with the step recorder is needed, %d found" % (machine["run_id"],
                                                                                             len(blocks)))
    levels = [lv for lv in machine["levels"] if lv["block"] == blocks[0]["block"] and lv["kind"] == "long"
              and lv["counted"]]
    return blocks[0], sorted(levels, key=lambda lv: -lv["m"])


def longest_prompt(machines):
    """The longest input text, in tokens, of the long levels that count on these machines."""
    longest = 0
    for mc in machines:
        for lv in mc["levels"]:
            if lv["kind"] == "long" and lv["counted"]:
                path = os.path.join(block_folder(mc, lv["block"]), lv["name"] + ".json")
                longest = max(longest, max(rules.load_result(path, path)["input_lens"]))
    return longest


def tables_document(machine, block, level_name):
    """Step 3's tables of one level of a block that ran with the step recorder (gap_tables.py's document), computed
    from the block's folder as gap_tables.py computes it."""
    at, folder = inquiry.at, block_folder(machine, block["block"])
    try:
        _, levels, clients, steps_files, finished_files = at.inventory(folder, False)
        engines = {g: at.load_engine(os.path.join(folder, n), g) for n, g in steps_files}
        apis = [at.load_api(os.path.join(folder, n), g) for n, g in finished_files]
    except (at.InputError, OSError) as e:
        raise Refused("%s: the block's folder lacks what step 3's analysis needs: %s" % (machine["run_id"], e))
    level = [lv for lv in levels if lv["name"] == level_name]
    if len(level) != 1:
        raise Refused("%s: the block's summary has no level %s" % (machine["run_id"], level_name))
    return inquiry.gap_tables.analyse(level[0], clients[level_name], engines, apis, at.read_limits(folder),
                                      os.path.basename(folder))[0]


def size_part(texts, size_machine, chunks, notes):
    """The table of the sizes and the chunk size the rule gives; then the two numbers of step 3's rule on the size
    block and on the chunks' inquiry block, the two numbers written beside them, the step-by-step check of the
    chunks, and the counts of the levels run with the step recorder. Everything is read by the frozen programs
    (chunk_size.py, inquiry.py); a document that is not the one of its level is refused there."""
    def num(x):
        return "{:,}".format(x)

    block_a, levels_a = recorder_levels(size_machine)
    block_b, levels_b = recorder_levels(chunks)
    at_a = [lv for lv in levels_a if lv["m"] == chunk_size.LOAD]
    at_b = [lv for lv in levels_b if lv["m"] == chunk_size.LOAD]
    if len(at_a) != 1 or len(at_b) != 1:
        raise Refused("one counted level at m = %g is needed in each block with the step recorder" % chunk_size.LOAD)
    size_doc = tables_document(size_machine, block_a, at_a[0]["name"])
    inquiry_doc = tables_document(chunks, block_b, at_b[0]["name"])
    if chunk_size.level_of(size_machine, size_doc)["name"] != at_a[0]["name"] \
            or chunk_size.level_of(chunks, inquiry_doc)["name"] != at_b[0]["name"]:
        raise Refused("a tables document is not the one of its block's level at m = %g" % chunk_size.LOAD)
    rps = "%.1f" % sc.down(at_a[0]["rate"])
    s = chunk_size.size_from(size_doc, at_a[0])
    if s["case"] != "rule":
        raise Refused("the chunk size is not given by the rule (%s): its sentence is not written by this program"
                      % s["case"])
    s_text, chunk_setup = num(s["size"]), setup_of(chunks)
    out = [texts["size.title"][0].format(setup_ref=block_a["setup"], rps=rps), "", texts["size.header"][0],
           "|---|---|---|"]
    out += ["| %s | %s | %s |" % (num(z["tokens"]), num(z["steps"]), "-" if z["idle_plus_busy_p95_ms"] is None
                                  else "%.2f" % z["idle_plus_busy_p95_ms"]) for z in s["sizes"]]
    if not at_a[0]["card"]["first_start"]:
        raise Refused("the size block does not follow its container's first server start: another scope line")
    longest = longest_prompt([size_machine, chunks])
    out += ["", "- " + texts["size.scope"][0].format(requests=num(at_a[0]["card"]["requests"])),
            "- " + texts["S.rule"][0].format(S_text=s_text),
            "- " + texts["S.limit"][0].format(n_long=num(longest), k_steps=-(-longest // s["size"]), S_text=s_text,
                                               setup=chunk_setup), ""]
    # the two numbers of step 3's rule, block by block
    read_a = inquiry.block_readings(block_folder(size_machine, block_a["block"]), at_a[0]["name"],
                                    chunk_size.STEP2_BUDGET)
    read_b = inquiry.read(chunks["folder"])
    if s["size"] != read_b["step_check"]["size"]:
        raise Refused("the chunks' machine ran with %s tokens per step, the rule gives %s"
                      % (read_b["step_check"]["size"], s["size"]))
    rows = []
    for doc, block, read in ((size_doc, block_a, read_a), (inquiry_doc, block_b, read_b)):
        n = chunk_size.a_and_b(doc)
        if n["to_decide"] or n["a"] != read["condition"]["a"]:
            raise Refused("%s: the document's numbers are to decide or are not those of the block (%s)"
                          % (block["setup"], n["to_decide"] or (n["a"], read["condition"]["a"])))
        rows.append((block["setup"], "| %s | %s | %s | %.1f%% |" % (block["setup"], num(n["m"]), num(n["a"]),
                                                                    100 * n["B"]), read["condition"]))
    try:
        together = chunk_size.side_by_side(size_doc, at_a[0]["card"], inquiry_doc, at_b[0]["card"])["notes"]
    except chunk_size.Refused as e:
        together = None
        notes.append("the two blocks with the step recorder are not put in one table: %s" % e)
    head = [texts["AB.header"][0], "|---|---|---|---|"]
    if together is not None:
        (_, row_a, c_a), (_, row_b, c_b) = rows
        out += [texts["AB.title"][0].format(rps=rps), ""] + head + [row_a, row_b, ""]
        out += ["- " + texts["AB.more"][0].format(
            g40_ref=c_a["a_over_40_ms"], g40=c_b["a_over_40_ms"],
            p95_mixed_ref="%.1f" % sc.up(c_a["p95_idle_plus_busy_ms"], 0.1), n_mixed_ref=num(c_a["mixed_steps"]),
            p95_mixed="%.1f" % sc.up(c_b["p95_idle_plus_busy_ms"], 0.1), n_mixed=num(c_b["mixed_steps"]))]
        if any(rules.me.FIRST_START_NOTE in n for n in together):
            out += ["- " + texts["AB.first"][0]]
    else:
        for setup, row, c in rows:
            out += [texts["AB.title"][1].format(rps=rps, setup_rec=setup), ""] + head + [row, ""]
            out += ["- " + texts["AB.more"][1].format(g40=c["a_over_40_ms"], n_mixed=num(c["mixed_steps"]),
                                                      p95_mixed="%.1f" % sc.up(c["p95_idle_plus_busy_ms"], 0.1)), ""]
    check = read_b["step_check"]
    if not check["holds"]:
        raise Refused("the step-by-step check of the chunks does not hold: nothing of that block is published")
    out += ["- " + texts["AB.none"][0].format(steps=num(check["steps"]), S_text=s_text,
                                             max_read=num(check["max_read"]))]
    for block, levels in ((block_a, levels_a), (block_b, levels_b)):
        out += ["- " + texts["clock.levels"][0].format(
            setup_rec=block["setup"], rps="%.1f" % sc.down(lv["rate"]), k40=num(lv["counts"]["over_tpot"]),
            k450=num(lv["counts"]["over_ttft"])) for lv in sorted(levels, key=lambda lv: lv["m"])]
    return out + [""]


def price_per_s(machine, prices):
    state = json.load(open(os.path.join(machine["folder"], "state.json"), encoding="utf-8"))
    if "price_per_s" in state:  # a publishable copy: the price per second is written there, not the bill
        return state["price_per_s"]
    if machine["run_id"] not in prices:
        raise Refused("%s: no bill in the prices file" % machine["run_id"])
    if len(state["containers"]) != 1 or "end" not in state:
        raise Refused("%s: not one container that ended" % machine["run_id"])
    seconds = sc._seconds(state["containers"][0]["start"], state["end"])
    return round(prices[machine["run_id"]]["usd"] / seconds, sc.PRICE_DECIMALS)


def costs(machines, m, price):
    """(per million output tokens, per million tokens, input and output): the highest over every run at m."""
    out, both = [], []
    for k, mc in enumerate(machines):
        for r in mc["runs"]:
            if r["m"] != m:
                continue
            block = [b for b in mc["blocks"] if b["block"] == r["block"]][0]
            path = os.path.join(mc["folder"], "block_%02d_%s" % (r["block"], block["setup"]), r["name"] + ".json")
            res = rules.load_result(path, path)
            out.append(sc.up(price[k] * 1e6 / (res["total_output_tokens"] / res["duration"])))
            both.append(sc.up(price[k] * 1e6 / ((res["total_output_tokens"] + res["total_input_tokens"])
                                               / res["duration"])))
    if not out:
        raise Refused("no run at m = %g" % m)
    return max(out), max(both)


def step2_figure(path):
    found = [P1_STEP2.match(line) for line in open(path, encoding="utf-8").read().split("\n")]
    found = [f for f in found if f]
    if len(found) != 1:
        raise Refused("%s: step 2's sentence is not there once (%d)" % (path, len(found)))
    return found[0].groups()


def winner(texts, name, how, first, second, reference, ranking, prices, step2_output):
    c = rank.confirm(name, how, first, second, reference, ranking)
    if c["to_decide"] or not c["confirmed"] or how != "load":
        raise Refused("the winner's sentences are written here for a winner by its load that its second machine "
                      "confirms (to decide: %s)" % (c["to_decide"] or "nothing"))
    m, setup = c["published"], setup_of(first)
    if setup_of(second) != setup:
        raise Refused("the two machines do not have the same setup")
    rate = rate_at(second, m)
    price = [price_per_s(first, prices), price_per_s(second, prices)]
    cost, cost_all = costs([first, second], m, price)
    out = ["- " + texts["P1.winner"][0].format(setup=setup, rate="%.1f" % rate, cost="%.2f" % cost,
                                              cost_all="%.2f" % cost_all)]
    mine_2 = rank.runs_at(second, m, rank.OWN_START)
    mine = rank.runs_at(first, m, rank.OWN_START) + mine_2  # the margin runs of both machines, as step 2
    allowed = {search.mlperf_max_over(r["completed"]) for r in mine}
    if len(allowed) != 1 or not all(r["holds"] for r in mine):
        raise Refused("the runs of the two machines at the published load: not all held, or not one allowed number")
    h = rules.heavier(m)
    fields = {"rate": "%.1f" % rate, "setup": setup, "n": len(mine), "allowed": allowed.pop(),
              "tpot": sc.span(min(r["over_tpot"] for r in mine), max(r["over_tpot"] for r in mine)),
              "ttft": sc.span(min(r["over_ttft"] for r in mine), max(r["over_ttft"] for r in mine))}
    heavier_1 = rank.runs_at(first, h, rank.OWN_START) if h is not None else []
    heavier_2 = heavier_1 + (rank.runs_at(second, h, rank.OWN_START) if h is not None else [])
    heavier_search = [r for r in first["runs"] if r["m"] == h and r["role"] == "search"] if h is not None else []
    if heavier_2:
        out.append("- " + texts["margin.winner"][0].format(rate_h="%.1f" % rate_at(first if heavier_1 else second, h),
                                                         n_h=len(heavier_2),
                                                         k_h=sum(1 for r in heavier_2 if r["holds"]), **fields))
    else:
        out.append("- " + texts["margin.winner.short"][0].format(**fields))
        if len(heavier_search) == 1 and heavier_search[0]["holds"] is False:
            out.append("- " + texts["margin.winner.search"][0].format(rate_h="%.1f" % rate_at(first, h),
                                                                       setup=setup))
    out.append("")
    rate_2, cost_all_2, cost_2 = step2_figure(step2_output)
    out.append("- " + texts["beside.winner"][0].format(rate_2=rate_2, cost_all_2=cost_all_2, cost_2=cost_2,
                                                      rate_ref="%.1f" % rate_at(reference, reference["f_r"]["m"])))
    if any(r["card"]["first_start"] for r in mine_2):
        out.append("- " + texts["winner.first_block"][0])
    machine_line = sc.MACHINE  # step 2's words for one machine of the "Machines:" line
    out += ["", "Machines: " + ", ".join(machine_line.format(k=k, run_id=mc["run_id"],
                                                              price="%.*f" % (sc.PRICE_DECIMALS, p))
                                          for k, (mc, p) in enumerate(zip((first, second), price), start=1)) + "."]
    return out


def under_runs(texts, machines, reference, notes, frozen):
    """What is written under a setup's table of runs: the rule's sentence, the freeze lines, the side by side."""
    out = []
    sentence, note = rule_sentence(texts, machines)
    if sentence:
        out.append("- " + sentence)
    if note:
        notes.append(note)
    for mc in machines:
        lines, n = freeze_lines(texts, mc)
        out += ["- " + x for x in lines]
        frozen.append(n)
    lines, _ = beside(texts, machines, reference)
    return out + [""] + lines


def report(texts, prices, step2_output, reference, remedies, also, second, size=None):
    ranking = rank.classify(remedies, reference)
    if ranking["to_decide"] or ranking["pending"] or not ranking["second_machine"]:
        raise Refused("the ranking is not made: %s" % (ranking["to_decide"] or ranking["pending"] or "no best"))
    best = ranking["best"]
    how = ranking["remedies"][best]["candidate"]
    out, notes, frozen = ["- " + texts["slow"][0], "- " + texts["freeze.rule"][0], ""], [], []
    if size:
        out += size_part(texts, size, remedies["chunks"], notes)
    for name, mc in list(remedies.items()) + [(None, mc) for mc in also]:
        if name == best:
            continue
        setup = setup_of(mc)
        out += ["- " + charge(texts, mc, reference), "", texts["tables.titles"][0].format(setup=setup), ""]
        out += by_load(texts, [mc]) + ["", texts["tables.titles"][1].format(setup=setup), ""]
        out += every_run(texts, [mc]) + [""] + under_runs(texts, [mc], reference, notes, frozen)
    first = remedies[best]
    setup = setup_of(first)
    if how != "load" or ranking["ties"]:
        raise Refused("the ranking's sentence is written here for a winner by its load, alone at its load")
    out += ["- " + charge(texts, first, reference),
            "- " + texts["ranking.result"][0].format(setup=setup, rate="%.1f" % rate_at(first, first["f_r"]["m"])),
            "", texts["tables.titles"][0].format(setup=setup), ""]
    out += by_load(texts, [first, second]) + ["", texts["tables.titles"][1].format(setup=setup), ""]
    out += every_run(texts, [first, second], chosen_with=(1,)) + [""]
    out += under_runs(texts, [first, second], reference, notes, frozen)
    out += winner(texts, best, how, first, second, reference, ranking, prices, step2_output)
    if any(r["card"]["first_start"] for r in second["runs"]):
        out += ["- " + first_start_note(texts, reference)]
    every = [mc for mc in list(remedies.values()) + list(also) + [second]]
    out.append(texts["cpu.line"][0].replace("{run_id} {fp}, ... .", ", ".join(
        "%s %.3f" % (mc["run_id"], sc.down(float(mc["cpu_fingerprint_s"]), 0.001)) for mc in every) + "."))
    out.append(versions_line(texts, every))
    n = sum(frozen)
    out += ["", "- " + (texts["freeze.count"][2] if n == 0 else texts["freeze.count"][1] if n == 1 else
                        texts["freeze.count"][0].format(n_frozen=n))]
    return out, notes


def main(argv):
    try:
        k = argv.index("--second")
        second_folder, argv = argv[k + 1], argv[:k] + argv[k + 2:]
        also = []
        while "--also" in argv:
            k = argv.index("--also")
            also.append(argv[k + 1])
            argv = argv[:k] + argv[k + 2:]
        size_args = None
        if "--size" in argv:
            k = argv.index("--size")
            size_args, argv = argv[k + 1], argv[:k] + argv[k + 2:]
        texts_path, prices_path, step2_output, reference_folder = argv[:4]
        named = dict(a.split("=", 1) for a in argv[4:])
        if not named or len(named) != len(argv[4:]):
            raise ValueError
    except (ValueError, IndexError):
        print(__doc__.split("Usage: ")[1].split("\nThe result files")[0])
        return 2
    try:
        texts = json.load(open(texts_path, encoding="utf-8"))["texts"]
        prices = json.load(open(prices_path, encoding="utf-8"))
        reference = rules.read_machine(reference_folder)
        remedies = {name: usable(rules.read_machine(folder)) for name, folder in named.items()}
        size = None
        if size_args:
            size = usable(rules.read_machine(size_args))
        lines, notes = report(texts, prices, step2_output, reference, remedies,
                              [usable(rules.read_machine(f)) for f in also],
                              usable(rules.read_machine(second_folder)), size)
    except (Refused, rules.Refused, rank.Refused, chunk_size.Refused, inquiry.Refused) as e:
        print("refused: %s" % e)
        return 2
    print("\n".join(lines))
    for note in notes:
        print("note: " + note, file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
