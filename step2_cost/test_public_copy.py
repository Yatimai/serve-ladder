"""Test of public_copy.py, the white list's copy of step 2's data, on invented run folders (written by
test_summarize_cost.py's helpers: machine 1 with a search block, two margin blocks, a failed attempt, and a block of
kind fixed after its exit blocks; machine 2 with a margin block and a margin block that ends with the gap): the copy
holds exactly the white list's files and fields, and summarize_cost.py makes the same output on it as on the run
folders, byte for byte.
The checks:
- the files: per container run_summary.json; per block copied and played (search, margin, exit; not the block of
  kind fixed, not the failed attempt; the exit blocks skipped are in the schedule only), in a folder named by the
  block's kind and rank, block_summary.json and the result file of each long level that counts (not the late one);
  nothing else (no state.json, settings.json, summary.json, check_report.json, log, metrics, GPU clocks);
- run_summary.json: its state holds exactly run_id, machine, price_per_s (7 decimals), router_version, the block
  lists of the blocks copied, by their names, each reason one of the closed list, and margin_loads when the search
  wrote them there; its settings only SETTINGS, margin_loads and the schedule of the blocks copied, each with its
  name (no name of the run, purpose, timeout, nor any other setting);
- block_summary.json: block (its name), setup, vllm, step_budgets, levels; the long levels only, each with LEVEL,
  its text set, C1 and C2;
- the result files: the fields of RESULT only, equal to the run's, its times rounded to the nanosecond and its
  start_times counted from the level's first request (its smallest value 0);
- the guard of the same settings on the copy: a setting that makes the result, changed on machine 2's copy, refused;
- refused: an out folder not empty; a result with another field holding text, also nested; a field of the white list
  that is not numbers; a field of the white list missing; a container whose blocks are all fixed; a block of another
  kind than search, margin or exit that did not finish (broken twice); a skipped block whose reason is not one the
  closed list knows; a copy given as a run folder; a long level whose name is not a level's; a text set that is not
  a place, a set file and an md5.
Planted defects (each must make its own check fail): generated_texts kept; nested strings not seen; start_times not
counted from the level's first request; the times not rounded to the nanosecond; a field outside the white list kept
(a level's python_hash_seed); a block of kind fixed copied (and with it a container whose blocks are all fixed); a
block's reason copied as the run folder writes it; the price per second not rounded; a setting of the container's
own kept (its purpose); the guard of the same settings blind on the copy (formats not compared).
Usage: python3 -I -B test_public_copy.py <empty work dir>   (exit code 0 if every check holds)
"""
import json
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import public_copy as pc  # noqa: E402
import summarize_cost as sc  # noqa: E402
import test_summarize_cost as tsc  # noqa: E402  (its writers of invented run folders)

CHECKS = []
SETUP = tsc.SETUP
PRICES = {"m1run": {"usd": 60.0}, "m2run": {"usd": 61.2}}
STATE_KEYS = {"run_id", "machine", "price_per_s", "router_version", "blocks_done", "blocks_failed",
              "blocks_retried", "blocks_skipped", "blocks_cut", "margin_loads"}
BLOCK_KEYS = {"block", "setup", "vllm", "step_budgets", "levels"}
LEVEL_KEYS = set(pc.LEVEL) | {"text_set", "C1", "C2"}
REASONS = (pc.FAILED, pc.RETRIED) + tuple(public for _, public in pc.SKIPPED)  # the closed list
PLACES = {"m1run": {"search_1": 0, "margin_1": 1, "margin_2": 2}, "m2run": {"margin_1": 0, "margin_2": 1}}  # of the
# copy's blocks in their run folder's schedule


def check(name, ok, *details):
    CHECKS.append((name, bool(ok), details))


def refused(fn, *a):
    try:
        fn(*a)
    except SystemExit as e:
        return str(e)
    except Exception as e:  # noqa: BLE001  (a crash is not a refusal)
        return "crash: %r" % e
    return None


def write_runs(work, tag, m2_extra=None, m2_state=None, m1_settings=None, m2_kinds=None):
    """Machine 1 (search, two margin blocks, two exit blocks skipped, then a block of kind fixed; its first margin
    block failed once) and machine 2 (a margin block, a margin block with the gap, two exit blocks skipped), as
    test_summarize_cost.py writes them; a setting of each container's own (purpose) and one more shared setting, which
    the copy must not keep."""
    a, b = os.path.join(work, tag + "_m1"), os.path.join(work, tag + "_m2")
    tsc.write_machine(a, "m1run", "2026-12-01 08:00:00", "2026-12-01 11:00:00", tsc.M1_KINDS, tsc.m1_blocks(),
                      state_extra={"margin_loads": tsc.LOADS, "blocks_retried": {"1": "a server or the router died"},
                                   "blocks_failed": {"1": "a server or the router died"}},
                      settings_extra=dict({"purpose": "machine 1's search and margin", "extra_setting": 1.19},
                                          **(m1_settings or {})))
    tsc.write_block(a, "block_01_%s.failed-20261201-090000" % SETUP,
                    [tsc.lv("level_02_m4", "long", "margin", 4, 4010, 352, over=90)])
    tsc.write_machine(b, "m2run", "2026-12-01 12:00:00", "2026-12-01 15:00:00", m2_kinds or tsc.M2_KINDS,
                      tsc.m2_blocks(),
                      settings_extra=dict({"margin_loads": tsc.LOADS, "door_open": False,
                                           "purpose": "machine 2's blocks", "extra_setting": 1.19}, **(m2_extra or {})),
                      state_extra=m2_state)
    return a, b


def files_of(root):
    return sorted(os.path.relpath(os.path.join(d, f), root) for d, _, fs in os.walk(root) for f in fs)


def decimals(x):
    text = repr(x)
    return len(text.split(".")[1]) if "." in text and "e" not in text else 99


def expected_files():
    out = ["m1run/run_summary.json", "m2run/run_summary.json"]
    for run, blocks in (("m1run", {"search_1": ["level_04_m4", "level_05_m3p36"],
                                   "margin_1": ["level_02_m4", "level_03_m4p76"],
                                   "margin_2": ["level_02_m4", "level_03_m4p76"]}),
                        ("m2run", {"margin_1": ["level_02_m4", "level_03_m4p76"],
                                   "margin_2": ["level_02_m4", "level_03_m4p76", "level_04_m4", "level_05_m4",
                                                "level_06_m4", "level_07_m4"]})):
        for b, levels in blocks.items():
            folder = "%s/%s_%s/" % (run, b, SETUP)
            out += [folder + "block_summary.json"] + [folder + x + ".json" for x in levels]
    return sorted(out)


def copy_checks(a, b, dst):
    """The good copy: (a list of (name, ok, details))."""
    out = []
    try:
        done = pc.copy_all(PRICES, [a, b], dst)
    except BaseException as e:  # noqa: BLE001  (a refusal or a crash fails the checks)
        return [("good copy: made", False, repr(e))]
    out.append(("good copy: the containers and their blocks copied, by their names (the block of kind fixed and the "
                "failed attempt not; the skipped exit blocks in the schedule, without a folder)",
                [(c["run_id"], c["machine"], c["blocks"]) for c in done["containers"]]
                == [("m1run", 1, ["search 1", "margin 1", "margin 2", "exit 1", "exit 2"]),
                    ("m2run", 2, ["margin 1", "margin 2", "exit 1", "exit 2"])], done))
    out.append(("good copy: exactly the white list's files", files_of(dst) == expected_files(), files_of(dst)))
    ok, details = True, []
    for run, src, usd in (("m1run", a, 60.0), ("m2run", b, 61.2)):
        with open(os.path.join(dst, run, sc.COPY_RUN)) as f:
            r = json.load(f)
        st, se = r["state"], r["settings"]
        with open(os.path.join(src, "settings.json")) as f:
            raw = json.load(f)
        names = [x["block"] for x in se["schedule"]]
        good = (set(r) == {"state", "settings"} and set(st) <= STATE_KEYS
                and names == list(sc.block_names(se["schedule"]).values()) and set(st["blocks_done"]) <= set(names)
                and all(set(st.get(key, {})) <= set(names) and set(st.get(key, {}).values()) <= set(REASONS)
                        for key in pc.BLOCK_LISTS)
                and st["price_per_s"] == round(usd / 10800.0, 7) and decimals(st["price_per_s"]) <= 7
                and set(se) <= set(pc.SETTINGS) | {"margin_loads", "schedule"}
                and not {"purpose", "name", "timeout_s", "door_open", "extra_setting"} & set(se)
                and all(se[k] == raw[k] for k in se if k != "schedule")
                and all(set(x) <= {"setup", "kind", "gap", "block"} and x["kind"] in pc.KINDS for x in se["schedule"]))
        ok &= good
        details.append((run, sorted(st), sorted(se)))
    out.append(("good copy: run_summary.json holds the white list's fields only (the price per second to 7 "
                "decimals; the blocks by their names, each reason one of the closed list; no setting of the "
                "container's own)", ok, details))
    ok, details = True, []
    for rel in files_of(dst):
        if not rel.endswith(sc.COPY_BLOCK):
            continue
        with open(os.path.join(dst, rel)) as f:
            bs = json.load(f)
        good = (set(bs) == BLOCK_KEYS and sc.block_folder(bs["block"], bs["setup"]) == rel.split("/")[1]
                and bs["vllm"] == ["0.34.0"]
                and bs["step_budgets"] == [16384, 16384] and all(set(lv) == LEVEL_KEYS and lv["kind"] == "long"
                                                                 for lv in bs["levels"]))
        ok &= good
        if not good:
            details.append((rel, sorted(bs)))
    out.append(("good copy: block_summary.json holds the block's name, vLLM, the step budgets and its long levels "
                "(the white list's fields, their text set, C1 and C2)", ok, details))
    ok, details = True, []
    for rel in files_of(dst):
        if rel.endswith(sc.COPY_BLOCK) or rel.endswith(sc.COPY_RUN):
            continue
        run, block, name = rel.split("/")
        with open(os.path.join(dst, rel)) as f:
            c = json.load(f)
        place = PLACES[run][block[:-len(SETUP) - 1]]
        with open(os.path.join(a if run == "m1run" else b, "block_%02d_%s" % (place, SETUP), name)) as f:
            raw = json.load(f)
        base = min(raw["start_times"])
        good = (set(c) == set(pc.RESULT)
                and all(c[k] == raw[k] for k in ("output_lens", "completed", "total_input_tokens",
                                                 "total_output_tokens"))
                and all(c[k] == [round(x, 9) for x in raw[k]] for k in ("ttfts", "latencies"))
                and c["duration"] == round(raw["duration"], 9)
                and min(c["start_times"]) == 0 and c["start_times"] == [round(x - base, 9) for x in raw["start_times"]]
                and c["latencies"] != raw["latencies"] and c["start_times"] != [x - base for x in raw["start_times"]])
        ok &= good
        if not good:
            details.append(rel)
    out.append(("good copy: the result files hold the white list's fields only, the run's values, the times rounded "
                "to the nanosecond, start_times counted from the level's first request", ok, details))
    return out


def same_output(work, a, b, dst):
    """summarize_cost.py on the run folders and on the copy: the same output, byte for byte."""
    with open(os.path.join(work, "prices.json"), "w") as f:
        json.dump(PRICES, f)
    with open(os.path.join(work, "verdict_public.json"), "w") as f:
        json.dump(tsc.VERDICT, f)
    cmd = [sys.executable, "-I", "-B", os.path.join(HERE, "summarize_cost.py"), os.path.join(work, "prices.json"),
           os.path.join(work, "verdict_public.json")]
    p = subprocess.run(cmd + [a, b], capture_output=True, text=True)
    q = subprocess.run(cmd + [os.path.join(dst, "m1run"), os.path.join(dst, "m2run")], capture_output=True, text=True)
    return p.returncode == 0 and q.returncode == 0 and p.stdout == q.stdout and len(p.stdout) > 1000, (
        p.stderr[-300:], q.stderr[-300:])


def main():
    work = sys.argv[1]
    if os.listdir(work):
        raise SystemExit("the work folder must be empty")
    a, b = write_runs(work, "good")
    dst = os.path.join(work, "copy")
    for x in copy_checks(a, b, dst):
        check(*x)
    ok, details = same_output(work, a, b, dst)
    check("summarize_cost.py: the same output on the run folders and on the copy, byte for byte", ok, *details)

    check("refused: an out folder not empty", "new empty folder" in (refused(pc.copy_all, PRICES, [a, b], dst) or ""))
    # the guard "the same settings" runs on the copy too: a setting changed in machine 2's copy is refused
    odd = os.path.join(work, "odd_copy")
    shutil.copytree(dst, odd, copy_function=os.link)  # hard links to the good copy, no data copied
    path = os.path.join(odd, "m2run", sc.COPY_RUN)
    with open(path) as f:
        run2 = json.load(f)
    os.unlink(path)  # a new file in place of the hard link: the good copy is never written through
    run2["settings"]["formats"] = {"nvfp4-step1": ["--max-model-len", "8192"]}
    with open(path, "w") as f:
        json.dump(run2, f)

    def odd_refused():
        msg = refused(sc.load_machines, [os.path.join(odd, "m1run"), os.path.join(odd, "m2run")], {})
        return msg is not None and "different settings: formats" in msg
    check("the copy: a setting that makes the result, changed on machine 2's copy, is refused (the guard of the same "
          "settings runs on the copy too)", odd_refused(), refused(sc.load_machines, [os.path.join(
              odd, "m1run"), os.path.join(odd, "m2run")], {}))
    for label, change, words in (
            ("a result with another field holding text", {"prompt_text": ["a prompt"]}, "carries text"),
            ("a result with text nested in a list", {"itls": [[0.01, ["text"]]]}, "carries text"),
            ("a field of the white list that is not numbers", {"duration": {"s": 1.0}}, "not numbers"),
            ("a field of the white list missing", {"completed": None}, "no completed")):
        ra, rb = write_runs(work, "bad_" + label.split()[2] + "_" + label.split()[-1])
        path = os.path.join(rb, "block_00_%s" % SETUP, "level_02_m4.json")
        with open(path) as f:
            data = json.load(f)
        for k, v in change.items():
            if v is None:
                del data[k]
            else:
                data[k] = v
        with open(path, "w") as f:
            json.dump(data, f)
        msg = refused(pc.clean_result, data, "x")
        check("refused: " + label, msg is not None and words in msg, msg)
    all_fixed = os.path.join(work, "all_fixed")
    tsc.write_machine(all_fixed, "fixedrun", "2026-12-01 16:00:00", "2026-12-01 17:00:00", ["fixed"],
                      {0: tsc.m1_blocks()[5]},
                      settings_extra={"name": "step2-hybrid-x"})
    msg = refused(pc.copy_all, dict(PRICES, fixedrun={"usd": 1.0}), [a, b, all_fixed], os.path.join(work, "out_fixed"))
    check("refused: a container whose blocks are all fixed (nothing of kind search, margin or exit)",
          msg is not None and "no block of kind" in msg, msg)
    ba, bb = write_runs(work, "broken", m2_state={"blocks_failed": {"4": "a server died"},
                                                  "blocks_retried": {"4": "a server died"}},
                        m2_kinds=tsc.M2_KINDS + ["fixed"])
    msg = refused(pc.copy_all, PRICES, [ba, bb], os.path.join(work, "out_broken"))
    check("refused: a block of kind fixed broken twice (not copied, and the tables depend on it)",
          msg is not None and "did not finish" in msg, msg)
    ra, rb = write_runs(work, "reason", m2_state={"blocks_skipped": {"2": "the exit door is closed",
                                                                     "3": "skipped for another reason"}})
    msg = refused(pc.copy_all, PRICES, [ra, rb], os.path.join(work, "out_reason"))
    check("refused: a skipped block whose reason is not one the closed list knows",
          msg is not None and "a reason the copy does not know" in msg, msg)
    msg = refused(pc.copy_all, PRICES, [os.path.join(dst, "m1run"), os.path.join(dst, "m2run")],
                  os.path.join(work, "out_copy"))
    check("refused: a copy given as a run folder", msg is not None and "publishable copy already" in msg, msg)
    for label, lv, words in (("a long level whose name is not a level's", {"name": "level_02 m4 text", "kind": "long",
                                                                           "role": "margin", "traffic": "texts"},
                              "not a level's name"),
                             ("a text set that is not a place, a set file and an md5",
                              {"name": "level_02_m4", "kind": "long", "role": "margin", "traffic": "texts",
                               "text_set": {"place": 2, "file": "a prompt", "md5": "x"}}, "text set")):
        msg = refused(pc.level_of, lv, {}, "x")
        check("refused: " + label, msg is not None and words in msg, msg)

    # planted defects: each patched in public_copy.py (or summarize_cost.py), then undone
    def planted(label, obj, name, fake, test):
        before = test()
        real = getattr(obj, name)
        setattr(obj, name, fake)
        try:
            after = test()
        except BaseException as e:  # noqa: BLE001  (a refusal or a crash also shows the defect)
            after = "raised: %r" % e
        finally:
            setattr(obj, name, real)
        check("planted defect seen: " + label, before is True and after is not True, before, after)

    n = [0]

    def good_copy():
        n[0] += 1
        pa, pb = write_runs(work, "planted%d" % n[0])
        return all(ok for _, ok, *_ in copy_checks(pa, pb, os.path.join(work, "planted%d_copy" % n[0])))
    real_clean = pc.clean_result
    planted("generated_texts kept", pc, "RESULT", pc.RESULT + ("generated_texts",), good_copy)
    with open(os.path.join(a, "block_01_%s" % SETUP, "level_02_m4.json")) as f:
        full = json.load(f)
    nested = dict(full, itls=[[0.01, ["text"]]])  # every field of the white list, and text nested in another field
    planted("nested strings not seen", pc, "has_string", lambda x: isinstance(x, str),
            lambda: "carries text" in (refused(pc.clean_result, nested, "x") or ""))
    planted("start_times not counted from the level's first request", pc, "clean_result",
            lambda data, where: dict(real_clean(data, where), start_times=data["start_times"]), good_copy)
    planted("the times not rounded to the nanosecond", sc, "TIME_DECIMALS", 17, good_copy)
    planted("a field outside the white list kept (a level's python_hash_seed)", pc, "LEVEL",
            pc.LEVEL + ("python_hash_seed",), good_copy)
    planted("a block of kind fixed copied", pc, "KINDS", pc.KINDS + ("fixed",), good_copy)
    with open(os.path.join(all_fixed, "state.json")) as f:
        fixed_state = json.load(f)
    with open(os.path.join(all_fixed, "settings.json")) as f:
        fixed_settings = json.load(f)
    planted("a container whose blocks are all fixed copied", pc, "KINDS", pc.KINDS + ("fixed",), lambda: "no block of "
            "kind" in (refused(pc.blocks_copied, fixed_state, fixed_settings, "fixedrun") or ""))
    planted("a block's reason copied as the run folder writes it", pc, "public_reason", lambda key, why, where: why,
            good_copy)
    planted("the price per second not rounded", sc, "PRICE_DECIMALS", 17, good_copy)
    planted("a setting of the container's own kept (its purpose)", pc, "SETTINGS", pc.SETTINGS + ("purpose",),
            good_copy)
    planted("the guard of the same settings blind on the copy (formats not compared)", sc, "WRITTEN",
            sc.WRITTEN + ("formats",), odd_refused)

    for name, ok, details in CHECKS:
        print("%-100s %s %s" % (name, "ok" if ok else "FAILED", " ".join(str(d)[:300] for d in details)
                                if not ok else ""))
    print("%d checks, %d failed" % (len(CHECKS), sum(not ok for _, ok, _ in CHECKS)))
    sys.exit(0 if all(ok for _, ok, _ in CHECKS) else 1)


if __name__ == "__main__":
    main()
