"""serve-ladder step4_remedies/reading4: the tests of mw.py, the exact one-sided Mann-Whitney test of the ranking.

Usage: PYTHONDONTWRITEBYTECODE=1 python3 -I -B test_mw.py
Prints one line per check ("ok" or "FAILED") and the counts; exit code 0 when every check holds and every planted
defect is seen.

The thresholds are counted again here, by listing every way to share the ranks (no table, no simulation):
  21 of 25, five against five: 12 of 252 ways, 4.76 %, and it is the one-sided 5 % threshold (20 would give 7.5 %);
  18 of 20, four against five: 4 of 126 ways, 3.2 %, the 5 % threshold too (17 would give 5.6 %);
  24 of 25 for the second machine: when both tests share the five reference runs, a first test that concluded at 21
  without cause is confirmed 29 times in 546, 5.3 % (at 21 it would be 667 in 3,003, about one time in five);
  20 of 20 when the second machine has four runs: 83 in 1,716, 4.8 %.

Planted defects: each one is a change of mw.py's text, loaded as a module; the checks it aims at must then fail.
"""
import os
import sys
import types
from fractions import Fraction

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import mw  # noqa: E402

RESULTS, QUIET = [], [False]
REF = [19, 20, 17, 20, 17]  # step 2's machine 1 at 9.42, its five margin runs


def check(name, ok, *details):
    RESULTS.append((name, bool(ok)))
    if not QUIET[0]:
        print("%-112s %s %s" % (name[:112], "ok" if ok else "FAILED", " ".join(str(d)[:300] for d in details)))


def refused(call, *words):
    """True when the call is refused (mw.Refused) with every given word in its reason."""
    try:
        call()
    except Exception as e:  # noqa: BLE001  (a planted defect's module has its own Refused class)
        return type(e).__name__ == "Refused" and all(w in str(e) for w in words)
    return False


def suite(m):
    # U: one-sided, an equal pair counts one half
    check("U counts the pairs where the first side is below, one half for an equal pair",
          m.u_statistic([1, 5], [3, 5]) == Fraction(5, 2), m.u_statistic([1, 5], [3, 5]))
    check("U is one-sided: the opposite question gives the complement",
          m.u_statistic([3, 5], [1, 5]) == Fraction(3, 2) and m.u_statistic([1, 2], [3, 4]) == 4
          and m.u_statistic([3, 4], [1, 2]) == 0)
    scores = {15: 5.0, 16: 5.0, 17: 4.0, 18: 3.0, 19: 2.5, 20: 1.0, 21: 0.0, 22: 0.0}  # as the second earlier output printed them
    got = {x: float(m.u_statistic([x], REF)) for x in scores}
    check("the score of one count against the five reference counts is the one counted before", got == scores,
          got)

    # the thresholds, counted again
    law55, law45, law54 = m.null_law(5, 5), m.null_law(4, 5), m.null_law(5, 4)
    check("five against five: 252 ways, U from 0 to 25, a symmetric law",
          sum(law55.values()) == 252 and min(law55) == 0 and max(law55) == 25
          and all(law55[u] == law55[25 - u] for u in law55), sum(law55.values()))
    t21, t20 = m.null_tail(5, 5, 21), m.null_tail(5, 5, 20)
    check("21 of 25: 12 of 252 ways, 4.76 %", t21 == Fraction(12, 252) and "%.2f" % (100 * t21) == "4.76",
          t21, "%.2f %%" % (100 * t21))
    check("21 is the one-sided 5 % threshold at five against five (20 of 25 would be 7.5 %)",
          m.critical_value(5, 5) == 21 and t20 == Fraction(19, 252) and t20 > m.ALPHA, m.critical_value(5, 5), t20)
    t18, t17 = m.null_tail(4, 5, 18), m.null_tail(4, 5, 17)
    check("18 of 20, four against five: 4 of 126 ways, 3.2 %",
          sum(law45.values()) == 126 and t18 == Fraction(4, 126) and "%.1f" % (100 * t18) == "3.2",
          t18, "%.2f %%" % (100 * t18))
    check("18 is the one-sided 5 % threshold at four against five (17 of 20 would be 5.6 %)",
          m.critical_value(4, 5) == 18 and t17 == Fraction(7, 126) and t17 > m.ALPHA, m.critical_value(4, 5), t17)
    check("five against four has the law of four against five (the same threshold serves both)", law54 == law45)
    check("the confirmation thresholds alone: 24 of 25 is 2 of 252 ways, 20 of 20 is 1 of 126",
          m.null_tail(5, 5, 24) == Fraction(2, 252) and m.null_tail(4, 5, 20) == Fraction(1, 126))
    check("the thresholds of the module are the written ones",
          m.THRESHOLDS == {"candidate": {(5, 5): 21, (4, 5): 18, (5, 4): 18},
                           "confirmation": {(5, 5): 24, (4, 5): 20}} and m.MIN_RUNS == 4, m.THRESHOLDS)

    # two tests that share the reference
    for sizes in ((3, 3, 3), (2, 3, 2), (3, 2, 4)):
        check("the joint law counted with the shortcut is the one counted pair by pair, sizes %s" % (sizes,),
              m.joint_null_law(*sizes) == m.joint_null_law_slow(*sizes))
    joint = m.joint_null_law(5, 5, 5)
    total = sum(joint.values())
    first = sum(w for (u1, _), w in joint.items() if u1 >= 21)
    check("reference 5, first machine 5, second machine 5: 756,756 ways; the first test concludes in 36,036 (4.76 %)",
          total == 756756 and first == 36036, total, first)
    p1, c24 = m.false_confirmation(5, 5, 5, 21, 24)
    _, c21 = m.false_confirmation(5, 5, 5, 21, 21)
    check("at 24 of 25, a first test that concluded without cause is confirmed 29 times in 546: 5.3 %",
          p1 == Fraction(1, 21) and c24 == Fraction(29, 546) and "%.1f" % (100 * c24) == "5.3",
          c24, "%.2f %%" % (100 * c24))
    check("at 21 of 25 it would be confirmed 667 times in 3,003, about one time in five",
          c21 == Fraction(667, 3003) and 0.20 < c21 < 0.25, c21, "%.1f %%" % (100 * c21))
    _, c20 = m.false_confirmation(5, 5, 4, 21, 20)
    check("a second machine of four runs, at 20 of 20: confirmed 83 times in 1,716, 4.8 %",
          c20 == Fraction(83, 1716) and "%.1f" % (100 * c20) == "4.8", c20, "%.2f %%" % (100 * c20))
    p18, c18_24 = m.false_confirmation(5, 4, 5, 18, 24)
    check("a first machine of four runs (18 of 20: 8,008 of 252,252 ways), then 24 of 25: 479 times in 8,008",
          p18 == Fraction(8008, 252252) and c18_24 == Fraction(479, 8008), p18, c18_24)


    # the test and its thresholds, on counts against the five reference counts
    def run(counts, purpose="candidate", ref=REF):
        r = m.mann_whitney_exact(counts, ref, purpose)
        return r["u_text"], r["threshold"], r["concludes"]

    check("candidate, five against five: U = 21 concludes", run([18, 18, 16, 16, 16]) == ("21", 21, True),
          run([18, 18, 16, 16, 16]))
    check("candidate, five against five: U = 20.5 (an equal pair) does not conclude",
          run([19, 18, 16, 16, 16]) == ("20.5", 21, False), run([19, 18, 16, 16, 16]))
    check("candidate, four against five: U = 18 of 20 concludes", run([18, 16, 16, 16]) == ("18", 18, True),
          run([18, 16, 16, 16]))
    check("candidate, four against five: U = 17.5 does not conclude", run([19, 16, 16, 16]) == ("17.5", 18, False),
          run([19, 16, 16, 16]))
    check("confirmation, five against five: U = 24 concludes, U = 23 does not",
          run([17, 16, 16, 16, 16], "confirmation") == ("24", 24, True)
          and run([17, 17, 16, 16, 16], "confirmation") == ("23", 24, False),
          run([17, 16, 16, 16, 16], "confirmation"), run([17, 17, 16, 16, 16], "confirmation"))
    check("the same counts at U = 23 conclude as a candidate: the confirmation is the stricter one",
          run([17, 17, 16, 16, 16]) == ("23", 21, True))
    check("confirmation, four against five: U = 20 of 20 concludes, U = 19 does not",
          run([16, 16, 16, 16], "confirmation") == ("20", 20, True)
          and run([17, 16, 16, 16], "confirmation") == ("19", 20, False))
    check("a side with more slow requests gets a low U and never concludes",
          run([22, 23, 24, 25, 21]) == ("0", 21, False), run([22, 23, 24, 25, 21]))
    r = m.mann_whitney_exact([19, 18, 16, 16, 16], REF)
    check("the result carries the pairs, the equal pairs and the exact chance of its threshold without effect",
          (r["pairs"], r["equal_pairs"], r["chance_without_effect"], r["n_fewer"], r["n_than"])
          == (25, 1, Fraction(1, 21), 5, 5), r)

    # the refusals
    check("fewer than four runs: the test is not done", refused(lambda: m.mann_whitney_exact([10, 10, 10], REF),
                                                                 "fewer than 4 runs"))
    check("fewer than four reference runs: not done either",
          refused(lambda: m.mann_whitney_exact([10, 10, 10, 10, 10], REF[:3]), "fewer than 4 runs"))
    check("four against four: no threshold is written, refused",
          refused(lambda: m.mann_whitney_exact([10, 10, 10, 10], REF[:4]), "no candidate threshold"))
    check("six against five: refused", refused(lambda: m.mann_whitney_exact([10] * 6, REF), "no candidate threshold"))
    check("confirmation at five against four: refused (the reference always has five runs)",
          refused(lambda: m.mann_whitney_exact([10] * 5, REF[:4], "confirmation"), "no confirmation threshold"))
    check("a count that is not a whole number is refused",
          refused(lambda: m.mann_whitney_exact([10.5, 10, 10, 10, 10], REF), "not whole")
          and refused(lambda: m.mann_whitney_exact([True, 10, 10, 10, 10], REF), "not whole")
          and refused(lambda: m.mann_whitney_exact([-1, 10, 10, 10, 10], REF), "not whole"))
    check("an unknown purpose is refused", refused(lambda: m.mann_whitney_exact([10] * 5, REF, "other"),
                                                   "unknown purpose"))

    # the direction, fixed before the counts are read
    led = m.Ledger()
    led.fix("remedy", "reference")
    out = led.test("remedy", "reference", [18, 18, 16, 16, 16], REF)
    check("a test whose question was fixed before runs, and the ledger keeps it",
          out["concludes"] is True and [(a, b) for a, b, _ in led.tests] == [("remedy", "reference")])
    check("the opposite question between the same sides is refused (a direction chosen after reading)",
          refused(lambda: led.test("reference", "remedy", REF, [18, 18, 16, 16, 16]), "was not fixed before"))
    check("a question that was never fixed is refused",
          refused(lambda: led.test("other", "reference", [1, 1, 1, 1, 1], REF), "was not fixed before"))
    check("no question is added once a count was read",
          refused(lambda: led.fix("other", "reference"), "before the counts are read"))
    led2 = m.Ledger()
    led2.fix("b", "a")
    check("fixing the opposite question is refused, fixing the same one again is not",
          refused(lambda: led2.fix("a", "b"), "opposite question") and led2.fix("b", "a") is None
          and led2.fixed("b", "a") and not led2.fixed("a", "b"))
    check("a side is not tested against itself", refused(lambda: m.Ledger().fix("a", "a"), "against itself"))


PLANTS = [
    ("an equal pair counted as a full pair", "2 if x < y else 1 if x == y else 0", "2 if x <= y else 0"),
    ("U counted the other way round", "2 if x < y else 1 if x == y else 0", "2 if x > y else 1 if x == y else 0"),
    ("the candidate threshold lowered to 20 of 25", "{(5, 5): 21, (4, 5): 18, (5, 4): 18}",
     "{(5, 5): 20, (4, 5): 18, (5, 4): 18}"),
    ("the four-against-five threshold lowered to 17 of 20", "{(5, 5): 21, (4, 5): 18, (5, 4): 18}",
     "{(5, 5): 21, (4, 5): 17, (5, 4): 17}"),
    ("the confirmation judged at the candidate threshold", "\"confirmation\": {(5, 5): 24, (4, 5): 20}",
     "\"confirmation\": {(5, 5): 21, (4, 5): 18}"),
    ("the test done with three runs", "MIN_RUNS = 4 ", "MIN_RUNS = 3 "),
    ("a test run without its question fixed", "        if not self.fixed(fewer, than):", "        if False:"),
    ("a question added after a count was read", "        if self._reading:", "        if False:"),
    ("the opposite question accepted", "        if self._fixed.get(key, (fewer, than)) != (fewer, than):",
     "        if False:"),
    ("the joint law's second U taken for the first", "            key = (u1, whole - u1)\n",
     "            key = (whole - u1, whole - u1)\n"),
]


def mutated(old, new):
    path = os.path.join(HERE, "mw.py")
    with open(path, encoding="utf-8") as f:
        src = f.read()
    assert src.count(old) == 1, "the planted defect's place is found %d times: %r" % (src.count(old), old[:60])
    mod = types.ModuleType("mw_planted")
    mod.__file__ = path
    exec(compile(src.replace(old, new), path, "exec"), mod.__dict__)
    return mod


def main(argv):
    if argv:
        print("usage: python3 -I -B test_mw.py")
        return 2
    suite(mw)
    base = list(RESULTS)
    failed = [name for name, ok in base if not ok]
    held = {name for name, ok in base if ok}
    print("\nchecks: %d, failed: %d" % (len(base), len(failed)))
    missed = []
    for label, old, new in PLANTS:
        del RESULTS[:]
        QUIET[0] = True
        try:
            suite(mutated(old, new))
            seen = [name for name, ok in RESULTS if not ok and name in held]
        except Exception as e:  # noqa: BLE001  (a crash also shows the defect)
            seen = ["crash: %s: %s" % (type(e).__name__, e)]
        QUIET[0] = False
        print("%s planted defect: %s%s" % ("seen  " if seen else "MISSED", label,
                                           " (%d checks fail, first: %s)" % (len(seen), seen[0][:90]) if seen else ""))
        if not seen:
            missed.append(label)
    print("\nplanted defects: %d, seen: %d, missed: %d" % (len(PLANTS), len(PLANTS) - len(missed), len(missed)))
    return 0 if not failed and not missed else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
