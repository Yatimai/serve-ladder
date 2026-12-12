"""serve-ladder, step 1: the publishable verdict, written by verdicts.publishable() from the measure's verdict
with the sentences changed after the measure (verdict_amended.json, written by verdicts.py): the same verdict without
the fields verdicts.py keeps for itself (verdicts.INTERNAL: the requests sent again, the status of the sentences),
refused unless every string it keeps sits in a known field (verdicts.TEXT_FIELDS: the sentences, the verdict words,
the next step), so that no question of a benchmark can pass. The file given is only read; the new file is written as
verdicts.py writes a verdict (keys sorted, indent 1). Step 2's quality line names the new file with its md5
(step2_cost/summarize_cost.py).
Usage: PYTHONDONTWRITEBYTECODE=1 python3 -I -B public_verdict.py <verdict_amended.json> <new file>
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import verdicts  # noqa: E402


def main(argv):
    if len(argv) != 2:
        raise SystemExit("usage: public_verdict.py <verdict_amended.json> <new file>")
    src, dst = argv
    if os.path.exists(dst):
        raise SystemExit("public_verdict.py: %s exists: the publishable verdict goes to a new file" % dst)
    with open(src) as f:
        out = json.load(f)
    try:
        pub = verdicts.publishable(out)
    except ValueError as e:
        raise SystemExit("public_verdict.py: %s: %s" % (src, e))
    with open(dst, "w") as f:
        json.dump(pub, f, indent=1, sort_keys=True)
    print(json.dumps({"written": dst, "left_out": [k for k in verdicts.INTERNAL]}))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
