"""serve-ladder, step 1: freeze into a new settings file the values stage 0 records (the files of the datasets must
be the frozen ones before a GPU is rented): MMLU-Pro's cache md5 (written by stage 0 from its
download at the frozen revision) and the md5 of the three files NVIDIA's preparation writes. They are copied from
stage 0's summary.json, never typed. Refused unless stage 0 ended ok, with the frozen revision and the frozen line
counts. The new settings go to a new file, the one the dry run takes (--settings <new.json>) and a new freeze lists;
the reviewed one is not replaced: test_nemo_eval_parts.py and test_launch_nemo_eval.py read it as it was before
stage 0. The new file says where its values come from (frozen_from: stage 0's run name and the md5 of the
summary.json read).
Usage: PYTHONDONTWRITEBYTECODE=1 python3 -I -B freeze_after_stage0.py <stage 0 summary.json> <settings.json> <new.json>
"""
import hashlib
import json
import os
import sys


def freeze(summary, s, summary_md5=None):
    """The settings with stage 0's values frozen, and the list of what changed; SystemExit when stage 0 cannot be
    trusted for it."""
    st = summary.get("steps") or {}
    if summary.get("stage") != "stage0" or st.get("ok") is not True:
        raise SystemExit("refused: not a stage 0 that ended ok")
    d, p = st.get("datasets") or {}, st.get("prepare") or {}
    mm = d.get("mmlu_pro") or {}
    if mm.get("revisions") != [s["datasets"]["mmlu_pro"]["revision"]] or not mm.get("md5"):
        raise SystemExit("refused: MMLU-Pro's cache is not at the frozen revision, or has no md5")
    out = json.loads(json.dumps(s))
    changed = []
    out["datasets"]["mmlu_pro"]["md5"] = mm["md5"]
    changed.append("datasets.mmlu_pro.md5: %d files" % len(mm["md5"]))
    for rel, want in out["datasets"]["prepared"].items():
        got = (p.get("prepared") or {}).get(rel) or {}
        if got.get("lines") != want["lines"] or not got.get("md5"):
            raise SystemExit("refused: %s has %s lines, not %s" % (rel, got.get("lines"), want["lines"]))
        if want.get("md5") not in (None, got["md5"]):
            raise SystemExit("refused: %s was frozen with another md5" % rel)
        want["md5"] = got["md5"]
        changed.append("datasets.prepared[%s].md5: %s" % (rel, got["md5"]))
    out["frozen_from"] = {"stage0_run_id": summary.get("run_id"), "summary_md5": summary_md5}
    changed.append("frozen_from: run %s, summary.json md5 %s" % (summary.get("run_id"), summary_md5))
    return out, changed


def main(argv):
    summary_path, settings_path, new_path = argv
    if os.path.exists(new_path):
        raise SystemExit("refused: %s exists" % new_path)
    with open(summary_path, "rb") as f:
        raw = f.read()
    summary = json.loads(raw)
    with open(settings_path) as f:
        s = json.load(f)
    out, changed = freeze(summary, s, hashlib.md5(raw).hexdigest())
    with open(new_path, "w") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
        f.write("\n")
    print("\n".join(changed))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
