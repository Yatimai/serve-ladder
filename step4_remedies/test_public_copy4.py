"""serve-ladder step4_remedies: tests of public_copy4.py on fabricated machines (reading4/fake_runs.py): the copy of
a machine reads as the machine does, holds nothing outside its white list, and a run folder that holds a text where
numbers are expected, an unknown reason or a failed block is refused.

Usage: PYTHONDONTWRITEBYTECODE=1 python3 -I -B test_public_copy4.py <a folder that does not exist yet>
"""
import json
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "reading4"))
import fake_runs  # noqa: E402
import public_copy4 as pc  # noqa: E402
import rules  # noqa: E402

FAILED = []


def check(name, got, want):
    if got != want:
        FAILED.append(name)
        print("FAILED %s\n  got:  %s\n  want: %s" % (name, got, want))


def refused(name, folder, dst, prices=None):
    try:
        pc.copy_run(folder, prices or {}, dst)
        check(name, "copied", "refused")
    except SystemExit as e:
        if not str(e).startswith(("public_copy4.py: ", "public_copy.py: ")):  # its own refusal, or step 2's check
            check(name, str(e), "a refusal of the copy")


def edit(path, change):
    doc = json.load(open(path, encoding="utf-8"))
    change(doc)
    json.dump(doc, open(path, "w", encoding="utf-8"))


def keys(x, out):
    if isinstance(x, dict):
        for k, v in x.items():
            out.add(k)
            keys(v, out)
    elif isinstance(x, list):
        for v in x:
            keys(v, out)
    return out


def main(argv):
    scratch = argv[0]
    fx = fake_runs.fixtures(os.path.join(scratch, "fx"), fake_runs.fake_world())
    n = [0]

    def fresh():
        n[0] += 1
        path = os.path.join(scratch, "copy_%02d" % n[0])
        os.makedirs(path)
        return path

    def variant(name):
        n[0] += 1
        path = os.path.join(scratch, "variant_%02d" % n[0], os.path.basename(fx[name]))
        shutil.copytree(fx[name], path)
        return path

    # the copy of a machine reads as the machine does (but its folder), for a plain machine and for one with a frozen
    # level run again and a late one
    for name in ("better", "replay", "none"):
        dst = fresh()
        run_id = pc.copy_run(fx[name], {}, dst)["run_id"]  # the copy's folder is named by the run_id
        raw, copied = rules.read_machine(fx[name]), rules.read_machine(os.path.join(dst, run_id))
        raw.pop("folder"), copied.pop("folder")
        check("the copy of %s reads as the machine" % name, json.dumps(copied, sort_keys=True, default=str),
              json.dumps(raw, sort_keys=True, default=str))
        found = set()
        for root, _, names in os.walk(dst):
            for f in names:
                keys(json.load(open(os.path.join(root, f), encoding="utf-8")), found)
        check("nothing forbidden in the copy of %s" % name,
              sorted(found & {"generated_texts", "itls", "start", "t0", "t1", "code_md5", "step4_md5", "settings_md5",
                              "duration_s", "start_times", "end_time"}), [])
    # a public name: the copy carries it in place of the run's own name, everywhere the reading shows a name, and
    # reads the same otherwise
    dst = fresh()
    raw = rules.read_machine(fx["better"])
    own = raw["run_id"]
    got = pc.copy_run(fx["better"], {}, dst, {own: "public_name_1"})["run_id"]
    copied = rules.read_machine(os.path.join(dst, "public_name_1"))
    raw.pop("folder"), copied.pop("folder")
    renamed = json.dumps(raw, sort_keys=True, default=str).replace(own, "public_name_1")
    check("a public name", (got, sorted(os.listdir(dst)), own in json.dumps(copied, default=str),
                            json.dumps(copied, sort_keys=True, default=str) == renamed),
          ("public_name_1", ["public_name_1"], False, True))
    try:
        pc.copy_run(fx["better"], {}, fresh(), {own: "Not Plain"})
        check("a public name that is not plain", "copied", "refused")
    except SystemExit:
        pass
    # the price per second: the bill over the container's seconds, 7 decimals; the bill itself is not copied
    dst = fresh()
    state = json.load(open(os.path.join(fx["better"], "state.json"), encoding="utf-8"))
    seconds = rules.sc._seconds(state["containers"][0]["start"], state["end"])
    pc.copy_run(fx["better"], {state["run_id"]: {"usd": 12.5}}, dst)
    copied = json.load(open(os.path.join(dst, state["run_id"], "state.json"), encoding="utf-8"))
    check("price per second", (copied.get("price_per_s"), copied.get("end"), "usd" in json.dumps(copied)),
          (round(12.5 / seconds, 7), True, False))

    # refusals. Each defect is planted in a copy of the fabricated machine's folder.
    block = "block_01_" + rules.read_machine(fx["better"])["blocks"][1]["setup"]
    v = variant("better")  # a text in a list of numbers of a result file
    edit(os.path.join(v, block, "level_02_m7p92.json"), lambda d: d["ttfts"].__setitem__(3, "a sentence"))
    refused("a text among the times of a result file", v, fresh())
    v = variant("better")  # a field of the result file that carries a text
    edit(os.path.join(v, block, "level_02_m7p92.json"), lambda d: d.__setitem__("prompts", ["a sentence"]))
    refused("a text field in a result file", v, fresh())
    v = variant("better")  # a text where the summary should hold a count
    edit(os.path.join(v, block, "summary.json"), lambda d: d["steps"]["levels"][1].__setitem__("errors", "a sentence"))
    refused("a text in a level's count", v, fresh())
    v = variant("better")  # a level's kind outside the closed list
    edit(os.path.join(v, block, "summary.json"), lambda d: d["steps"]["levels"][1].__setitem__("traffic", "a sentence"))
    refused("a word outside the closed list", v, fresh())
    v = variant("better")  # a reason of a skipped block that the copy does not know
    edit(os.path.join(v, "state.json"),
         lambda d: d["blocks_skipped"].__setitem__(sorted(d["blocks_skipped"])[0], "a sentence"))
    refused("an unknown reason", v, fresh())
    refused("a failed block", fx["lost"], fresh())
    # a folder that is not new and empty
    dst = fresh()
    open(os.path.join(dst, "something"), "w").close()
    with open(os.path.join(scratch, "no_prices.json"), "w", encoding="utf-8") as f:
        f.write("{}")
    try:
        pc.main([os.path.join(scratch, "no_prices.json"), dst, fx["better"]])
        check("a folder that is not empty", "copied", "refused")
    except SystemExit:
        pass
    print("%d failed" % len(FAILED) if FAILED else "all passed")
    return 1 if FAILED else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
