"""step4_remedies: make_step4_settings.py run as a program, then check_step4_settings (launch_remedies.py) and the
English guard (check_english.py) on every settings file it wrote: the names step 4's runs will carry.

Usage (with the modal client installed, nothing is sent to Modal):
  PYTHONDONTWRITEBYTECODE=1 <python with modal> -I -B test_make_step4_settings.py <empty work dir>
Prints one line per check ("ok" or "FAILED") and the count; exit code 0 when every check holds.

| case | what happens | what must come out |
|---|---|---|
| all the files | the program on settings/step3-base.json, with --chunk-size 1024 | nine files, each named by its "name"; the names and their kinds of container (template_of); each one's timeout is the table's; check_step4_settings passes each of them against step 2's format; a run name made from the settings' name passes the launcher's rule; no French word |
| without the size | the same without --chunk-size | the five files that do not wait for the size, and the program says so |
| the second machine | --second-machine on the chunks' settings and a fabricated state.json of its first machine | step4-chunks-m2.json, which passes the same checks; the first machine's GPUs are those to refuse |
| the routing's second machine | second_machine() on the routing's settings and a fabricated state of its first machine, its pair at 4.76, with a timeout given here for that load | step4-routing-m2, which keeps the router's rule and the routing's setup, does not name the search's loads and passes the same checks |
| a name step 4 does not know | a written file given another name, and the names step 4 had before (written backwards here) | check_step4_settings refuses each: the settings' name is none of step 4's |
| a block more | a margin block added to a written file | refused: the blocks are not those expected |
| the routing | the two files of the router's rule kv_aware on the chunks' setup | the chunks' files but for the router's rule, the names, the timeouts, the remedy, the search's loads and the trial's level; refused: that rule without that remedy and the reverse, another router version, a search from another load, the search's loads in another machine's settings, the trial's level at 7.92, kv_aware with the separation's setup in the settings, kv_aware on a machine whose blocks run another setup than the routing's |
| a search alone | the routing's machine written with --chunk-size 1280, cut here after its search and named step4-search-routing-1280 | accepted, of the kind search_routing; refused: a block more, a search not from 4.76, a name whose size is not the setup's, the chunks' router, a name without its size |
"""
import json
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "step2_cost"))
sys.path.insert(0, HERE)
import check_english  # noqa: E402
import launch_remedies as lr  # noqa: E402
import make_step4_settings as mss  # noqa: E402

PROGRAM = os.path.join(HERE, "make_step4_settings.py")
STEP3 = os.path.join(HERE, "..", "settings", "step3-base.json")
KINDS = {"step4-size": "size", "step4-trial-chunks": "trial", "step4-chunks": "machine_chunks",
         "step4-trial-mtp": "trial", "step4-mtp": "machine", "step4-trial-separation": "trial_separation",
         "step4-separation": "machine", "step4-trial-routing": "trial_routing", "step4-routing": "machine"}
NO_SIZE = ("step4-mtp", "step4-separation", "step4-size", "step4-trial-mtp", "step4-trial-separation")
BEFORE = ["step4-" + w[::-1] for w in ("elliat", "xuaecrom-iasse", "xuaecrom", "ptm-iasse", "noitarapes-iasse")]
RESULTS = []


def check(name, ok, *details):
    RESULTS.append((name, bool(ok)))
    print("%-118s %s %s" % (name[:118], "ok" if ok else "FAILED",
                            " ".join(" ".join(str(d).split())[:200] for d in details)))


def program(*args):
    r = subprocess.run([sys.executable, "-I", "-B", PROGRAM] + list(args), capture_output=True, text=True,
                       env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
    return r.returncode, r.stdout + r.stderr


def read(folder):
    out = {}
    for f in sorted(os.listdir(folder)):
        with open(os.path.join(folder, f)) as h:
            out[f] = json.load(h)
    return out


def run_name(name, day="20261207", n=1):
    return "%s_%s_%d" % (name.replace("-", "_"), day, n)


def main(argv):
    if len(argv) != 1 or not os.path.isdir(argv[0]) or os.listdir(argv[0]):
        print("usage: <python with modal> -I -B test_make_step4_settings.py <empty work dir>")
        return 2
    work = argv[0]
    if lr.mr._md5(lr.STEP2_SETTINGS) != lr.STEP2_SETTINGS_MD5:
        print("step 2's settings are not the file whose md5 the launcher holds: nothing is checked")
        return 2
    with open(lr.STEP2_SETTINGS) as f:
        step2 = json.load(f)["settings"]["formats"][lr.STEP2_FORMAT]
    # all the files
    full = os.path.join(work, "all")
    os.makedirs(full)
    rc, text = program(STEP3, full, "--chunk-size", "1024")
    files = read(full) if rc == 0 else {}
    check("the program, with --chunk-size 1024: exit code 0 and nine files, each named by its name",
          rc == 0 and sorted(files) == sorted(n + ".json" for n in KINDS)
          and all(s.get("name") + ".json" == f for f, s in files.items()), rc, sorted(files), text[-300:])
    check("the names are step 4's, each with its kind of container", {s["name"]: lr.template_of(s["name"])
                                                                      for s in files.values()} == KINDS)
    check("each file's timeout is the one of the table, which holds these nine names and no other",
          sorted(mss.TIMEOUT_S) == sorted(KINDS) and all(s["timeout_s"] == mss.TIMEOUT_S[s["name"]]
                                                         for s in files.values()))
    errors = {s["name"]: lr.check_step4_settings(s, run_name(s["name"]), step2=step2) for s in files.values()}
    check("check_step4_settings passes each of the nine files, against step 2's format",
          len(errors) == 9 and not any(errors.values()), {n: e[:2] for n, e in errors.items() if e})
    rule = {s["name"]: bool(re.fullmatch(re.escape(s["name"].replace("-", "_")) + r"_\d{8}_[1-9]\d*",
                                         run_name(s["name"]))) for s in files.values()}
    check("a run name made from each settings' name passes the launcher's rule (name_<yyyymmdd>_<n>)",
          len(rule) == 9 and all(rule.values()), rule)
    french = check_english.french_in(HERE, [os.path.join(full, f) for f in sorted(files)])
    check("the English guard finds no French word in the nine files (nor in this folder)", french == [], french[:5])
    chunks = [st for s in files.values() for st in s["setups"].values() if st.get("remedy") == "chunks"]
    check("the chunk size given is in every chunks' setup and in its format", len(chunks) == 3 and all(
        st["expected_args_extra"] == {"max_num_scheduled_tokens": 1024} for st in chunks) and all(
        f[-2:] == ["--max-num-scheduled-tokens", "1024"] for s in files.values() for n, f in s["formats"].items()
        if "chunk" in n), [st.get("expected_args_extra") for st in chunks])
    # without the size
    part = os.path.join(work, "no_size")
    os.makedirs(part)
    rc, text = program(STEP3, part)
    check("without --chunk-size: the five files that do not wait for the size, and the program says so",
          rc == 0 and sorted(read(part)) == sorted(n + ".json" for n in NO_SIZE) and "no --chunk-size" in text,
          rc, sorted(os.listdir(part)), text[-200:])
    check("the files written without the size are the same as with it",
          all(read(part)[n + ".json"] == files.get(n + ".json") for n in NO_SIZE))
    # the second machine
    if "step4-chunks.json" in files:
        first = os.path.join(work, "first")
        os.makedirs(first)
        state = {"run_id": run_name("step4-chunks"), "margin_loads": {"L": 7.92, "Lp": 9.42, "Lpp": 11.2, "H": 6.70},
                 "containers": [{"gpus": ["0, GPU-aaaa, NVIDIA B200", "1, GPU-bbbb, NVIDIA B200"]}]}
        with open(os.path.join(first, "state.json"), "w") as f:
            json.dump(state, f)
        second = os.path.join(work, "second")
        os.makedirs(second)
        rc, text = program("--second-machine", os.path.join(full, "step4-chunks.json"),
                           os.path.join(first, "state.json"), second)
        m2 = read(second) if rc == 0 else {}
        s2 = m2.get("step4-chunks-m2.json") or {}
        e2 = lr.check_step4_settings(s2, run_name("step4-chunks-m2", "20261208"), step2=step2) if s2 else ["absent"]
        check("the second machine: step4-chunks-m2.json, of the kind second_machine, passes the same checks; it "
              "names its first machine and refuses its GPUs",
              rc == 0 and sorted(m2) == ["step4-chunks-m2.json"] and lr.template_of(s2.get("name", "")) ==
              "second_machine" and e2 == [] and s2["step4"] == {"first_machine": run_name("step4-chunks"),
                                                               "refuse_gpus": ["GPU-aaaa", "GPU-bbbb"]}
              and s2["timeout_s"] == mss.TIMEOUT_M2_S[7.92]
              and check_english.french_in(HERE, [os.path.join(second, "step4-chunks-m2.json")]) == [],
              rc, sorted(m2), e2[:2], text[-200:])
    # the routing's second machine: it has no search, so it does not name its first machine's search's loads
    if "step4-routing.json" in files:
        first_r = files["step4-routing.json"]
        state = {"run_id": run_name("step4-routing", "20261209"),
                 "margin_loads": {"L": 4.76, "Lp": 5.66, "Lpp": 6.70, "H": 4.00},
                 "containers": [{"gpus": ["0, GPU-aaaa, NVIDIA B200", "1, GPU-bbbb, NVIDIA B200"]}]}
        saved = dict(mss.TIMEOUT_M2_S)
        mss.TIMEOUT_M2_S.setdefault(4.76, 20400)  # for this check only, while no second machine is priced at 4.76
        try:
            r2 = mss.second_machine(first_r, state)
        finally:
            mss.TIMEOUT_M2_S.clear()
            mss.TIMEOUT_M2_S.update(saved)
        e2 = lr.check_step4_settings(r2, run_name("step4-routing-m2", "20261210"), step2=step2)
        check("the routing's second machine (its pair at 4.76, a timeout given here): step4-routing-m2, of the kind "
              "second_machine, keeps the router's rule and the routing's setup, does not name the search's loads and "
              "passes the same checks",
              lr.template_of(r2["name"]) == "second_machine" and "search4_loads" not in r2
              and r2["router"] == first_r["router"] and r2["setups"] == first_r["setups"]
              and r2["margin_loads"] == state["margin_loads"] and e2 == [], sorted(r2), e2[:2])
    # names step 4 does not know, and a block more
    none = "the settings' name is none of step 4's"
    size = files.get("step4-size.json") or {}
    refused = {name: lr.check_step4_settings(dict(size, name=name), run_name(name), step2=step2)
               for name in ["step4-other"] + BEFORE}
    check("a settings file under a name step 4 does not know is refused, and so is each name step 4 had before",
          len(refused) == 6 and all(none in e for e in refused.values()) and all(
              lr.template_of(name) is None for name in refused), {n: e[:1] for n, e in refused.items()})
    more = json.loads(json.dumps(files.get("step4-mtp.json") or {"schedule": [{}]}))
    more["schedule"].append(dict(more["schedule"][1]))
    e = lr.check_step4_settings(more, run_name("step4-mtp"), step2=step2)
    check("a block added to a written file is refused: the blocks are not those expected",
          any("the blocks are not those expected for step4-mtp" in x for x in e), e[:2])
    # the routing: the chunks' files but for the router's rule and what goes with it
    def run_check(s):
        return lr.check_step4_settings(s, run_name(s.get("name", "")), step2=step2)

    def changed(a, b):
        return sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))

    ch_t, ch_m = files.get("step4-trial-chunks.json") or {}, files.get("step4-chunks.json") or {}
    ro_t, ro_m = files.get("step4-trial-routing.json") or {}, files.get("step4-routing.json") or {}
    sep_m = files.get("step4-separation.json") or {}
    check("the routing's trial is the chunks' trial but for its name, its timeout, the router, its setup and its level",
          changed(ch_t, ro_t) == ["name", "router", "schedule", "setups", "timeout_s"], changed(ch_t, ro_t))
    check("the routing's machine is the chunks' machine but for its name, its timeout, the router, its setups, its "
          "blocks (no inquiry, so no format and no model with the plugin) and its search's loads",
          changed(ch_m, ro_m) == ["formats", "models", "name", "router", "schedule", "search4_loads", "setups",
                                  "timeout_s"]
          and all(ch_m.get(key, {}).get(n) == v for key in ("formats", "models") for n, v in ro_m.get(key, {}).items())
          and changed(ro_t, ro_m) == ["name", "schedule", "search4_loads", "timeout_s"],
          changed(ch_m, ro_m), changed(ro_t, ro_m))
    one = "nvidia-nvfp4-2x1-chunk1024"
    check("the routing's router: the chunks' but for its rule, kv_aware; its setup: the chunks' but for its name and "
          "its remedy; the same format and model entry",
          all(s.get("router") == dict(ch_m.get("router") or {}, policy="kv_aware")
              and s.get("setups") == {one + "-kv": dict((ch_m.get("setups") or {}).get(one) or {}, remedy="routing")}
              and s.get("formats") == ch_t.get("formats") and s.get("models") == ch_t.get("models")
              for s in (ro_t, ro_m)) and (ch_m.get("router") or {}).get("policy") == "power_of_two",
          ro_m.get("router"), ro_m.get("setups"))
    check("the routing's blocks: one long level at 4.76 with 4,000 requests for the trial; a search, five margin "
          "blocks and five exit blocks for the machine, whose search starts at 4.76 and stops the machine below it",
          ro_t.get("schedule") == [{"kind": "fixed", "setup": one + "-kv", "levels": [{"m": 4.76, "requests": 4000}]}]
          and [b.get("kind") for b in ro_m.get("schedule", [])] == ["search4"] + ["margin"] * 5 + ["exit"] * 5
          and {b.get("setup") for b in ro_m.get("schedule", [])} == {one + "-kv"}
          and ro_m.get("search4_loads") == {"start": 4.76, "floor": 4.76} and "search4_loads" not in ro_t,
          ro_t.get("schedule"), ro_m.get("search4_loads"))

    def variant(s, **keys):
        out = json.loads(json.dumps(s))
        for k, v in keys.items():
            if v is None:
                out.pop(k, None)
            else:
                out[k] = v
        return out

    def with_remedy(s, remedy):
        out = json.loads(json.dumps(s))
        for st in out["setups"].values():
            st["remedy"] = remedy
        return out
    if ro_t and ro_m and ch_m and sep_m:
        cases = (
            ("the routing's remedy under power_of_two", variant(ro_m, router=ch_m["router"]), "goes with the remedy"),
            ("kv_aware on the chunks' machine", variant(ch_m, router=ro_m["router"]), "goes with the remedy"),
            ("kv_aware on the chunks' machine with the routing's setup beside, which no block runs",
             variant(ch_m, router=ro_m["router"],
                     **{key: dict(ch_m[key], **ro_m[key]) for key in ("setups", "models", "formats")}),
             "goes with the remedy"),
            ("kv_aware under another router version", variant(ro_m, router=dict(ro_m["router"], version="0.1.16")),
             "under vllm-router 0.1.17 only"),
            ("a rule the router check does not know", variant(ro_m, router=dict(ro_m["router"], policy="kv_awar")),
             "router needs exactly policy"),
            ("the routing's machine without its search's loads", variant(ro_m, search4_loads=None),
             "names its search's loads"),
            ("the routing's search from 7.92", variant(ro_m, search4_loads={"start": 7.92, "floor": 9.42}),
             "names its search's loads"),
            ("the search's loads in the chunks' settings", variant(ch_m, search4_loads={"start": 4.76, "floor": 4.76}),
             "only the routing's machine names"),
            ("the search's loads in the routing's trial", variant(ro_t, search4_loads={"start": 4.76, "floor": 4.76}),
             "only the routing's machine names"),
            ("the routing's trial with the level at 7.92", variant(ro_t, schedule=[dict(
                ro_t["schedule"][0], levels=[{"m": 7.92, "requests": 4005}])]), "the blocks are not those expected"),
            ("the routing's machine with the chunks' remedy", with_remedy(ro_m, "chunks"), "goes with the remedy"),
            ("kv_aware with the separation's setup beside the routing's",
             variant(ro_m, **{key: dict(ro_m[key], **sep_m[key]) for key in ("setups", "models", "formats")}),
             "does not go with the separation"),
            ("the routing's setup without its chunk size", variant(ro_m, formats={
                k: [x for x in v if x not in ("--max-num-scheduled-tokens", "1024")]
                for k, v in ro_m["formats"].items()}), "options beyond step 2's"))
        for label, s, want in cases:
            e = run_check(s)
            check("refused: " + label, any(want in x for x in e), e[:3])
        # a search alone: the routing's machine of another chunk size, cut after its search
        other = os.path.join(work, "size1280")
        os.makedirs(other)
        rc, text = program(STEP3, other, "--chunk-size", "1280")
        ro_1280 = (read(other) if rc == 0 else {}).get("step4-routing.json") or {}
        alone = variant(ro_1280, name="step4-search-routing-1280", schedule=ro_1280.get("schedule", [])[:1],
                        timeout_s=3300) if ro_1280 else {}
        check("a search alone (the routing's machine with --chunk-size 1280, cut after its search): accepted, of the "
              "kind search_routing, one search4 block on the setup of 1,280 behind kv_aware, its loads from 4.76",
              bool(alone) and run_check(alone) == [] and lr.template_of(alone["name"]) == "search_routing"
              and lr.search_size(alone["name"]) == 1280
              and alone["schedule"] == [{"kind": "search4", "setup": "nvidia-nvfp4-2x1-chunk1280-kv"}]
              and alone["router"]["policy"] == "kv_aware"
              and alone["search4_loads"] == {"start": 4.76, "floor": 4.76}
              and changed(ro_m, variant(ro_1280, name=ro_m["name"])) == ["formats", "models", "schedule", "setups"],
              run_check(alone)[:3] if alone else text[:200])
        if alone:
            cases = (
                ("a search alone with a margin block", variant(alone, schedule=ro_1280["schedule"][:2]),
                 "the blocks are not those expected"),
                ("a search alone from 2.83", variant(alone, search4_loads={"start": 2.83, "floor": 2.83}),
                 "names its search's loads"),
                ("a search alone without its search's loads", variant(alone, search4_loads=None),
                 "names its search's loads"),
                ("a search alone whose name gives another size", variant(alone, name="step4-search-routing-1536"),
                 "the chunk size its name gives"),
                ("a search alone on the size of the machine, under the name of 1,280",
                 variant(ro_m, name="step4-search-routing-1280", schedule=ro_m["schedule"][:1], timeout_s=3300),
                 "the chunk size its name gives"),
                ("a search alone under the chunks' router", variant(alone, router=ch_m["router"]),
                 "goes with the remedy"),
                ("a search alone whose name has no size", variant(alone, name="step4-search-routing-"),
                 "none of step 4's"),
                ("a search alone whose size starts with 0", variant(alone, name="step4-search-routing-01280"),
                 "none of step 4's"))
            for label, s, want in cases:
                e = run_check(s)
                check("refused: " + label, any(want in x for x in e), e[:3])
        bad = {repr(named): lr.mr.search4_loads_refused(named) for named in (
            {"start": 4.76}, {"start": 4.76, "floor": 4.76, "more": 1}, {"start": 4.75, "floor": 4.76},
            {"start": 4.76, "floor": 4.00}, {"start": True, "floor": 4.76}, [4.76, 4.76], None)}
        check("the search's loads: refused without both keys, with another key, off the grid, with a floor heavier "
              "than the start; accepted on the grid with the floor at the start or lighter",
              all(bad.values()) and lr.mr.search4_loads_refused({"start": 4.76, "floor": 4.76}) is None
              and lr.mr.search4_loads_refused({"start": 7.92, "floor": 9.42}) is None, bad)
    failed = [name for name, ok in RESULTS if not ok]
    print("%d checks, %d failed" % (len(RESULTS), len(failed)))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
