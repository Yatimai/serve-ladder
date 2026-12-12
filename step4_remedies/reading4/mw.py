"""serve-ladder step4_remedies/reading4: mw.py, the exact one-sided Mann-Whitney test of step 4's ranking, on the
numbers of slow requests of a few runs.

The question of a test is one-sided and fixed before any count is read: "does side A have fewer slow requests than
side B?". U counts, over every pair (a run of A, a run of B), 1 when A's count is below B's and one half when they are
equal; it goes from 0 to n_A x n_B. The test concludes when U reaches the threshold written for its sizes:
  candidate     (a remedy's first machine against step 2's machine 1; the tie between two remedies)
                5 against 5: U >= 21 of 25; 4 against 5, a lost block: U >= 18 of 20;
  confirmation  (the winner's second machine against step 2's machine 1)
                5 against 5: U >= 24 of 25; 4 against 5: U >= 20 of 20.
With fewer than four runs on a side the test is not done; sizes without a written threshold are refused.
5 against 4 (the tie between two remedies when the simpler one lost a block) takes the threshold of 4 against 5: the
law of U without effect is the same for both (null_law; checked by test_mw.py).

What the thresholds are worth is counted here, not taken from a table: null_law gives the exact law of U when nothing
differs and no two counts are equal (every way to share the ranks), joint_null_law the joint law of two tests that
share the same reference runs (the first machine's and the second machine's, both against step 2's machine 1).

The direction. A Ledger holds the questions: each is fixed from the names of its two sides only (fix), before the
ledger reads any count; once a count has been read no question can be added, a test whose question was not fixed is
refused, and so is the opposite question between the same two sides (a direction chosen after reading).

Python standard library only; nothing is read or written.
"""
import itertools
from fractions import Fraction

MIN_RUNS = 4  # with fewer runs on a side the test is not done
ALPHA = Fraction(5, 100)  # the candidate thresholds are the one-sided 5 % ones (critical_value)
# {purpose: {(runs of the side asked to have fewer, runs of the other side): the least U that concludes}}
THRESHOLDS = {"candidate": {(5, 5): 21, (4, 5): 18, (5, 4): 18},
              "confirmation": {(5, 5): 24, (4, 5): 20}}


class Refused(Exception):
    """The test is not done: too few runs, sizes without a written threshold, counts that are not counts, or a direction
    that was not fixed before the counts were read."""


def u_statistic(fewer, than):
    """U of the question "does `fewer` have fewer than `than`?": over every pair (x of fewer, y of than), 1 when
    x < y and one half when x == y; a Fraction (a whole number or a half)."""
    return Fraction(sum(2 if x < y else 1 if x == y else 0 for x in fewer for y in than), 2)


def null_law(n_a, n_b):
    """The exact law of U when nothing differs and no two counts are equal: {U: the number of ways}, over every way to
    give n_a of the n_a + n_b ranks to the first side (its U counts the pairs where its rank is the lower one)."""
    law = {}
    ranks = range(n_a + n_b)
    for mine in itertools.combinations(ranks, n_a):
        inside = set(mine)
        u = sum(1 for x in mine for y in ranks if y not in inside and x < y)
        law[u] = law.get(u, 0) + 1
    return law


def null_tail(n_a, n_b, u_min):
    """The exact chance, without effect and without equal counts, that U is at least u_min (a Fraction)."""
    law = null_law(n_a, n_b)
    return Fraction(sum(ways for u, ways in law.items() if u >= u_min), sum(law.values()))


def critical_value(n_a, n_b, alpha=ALPHA):
    """The least U whose chance without effect (null_tail) is at most alpha; None when even the largest U is not."""
    law = null_law(n_a, n_b)
    total, above, best = sum(law.values()), 0, None
    for u in sorted(law, reverse=True):
        above += law[u]
        if Fraction(above, total) > alpha:
            break
        best = u
    return best


def joint_null_law(n_ref, n_first, n_second):
    """Two tests that share the same reference runs, when nothing differs and no two counts are equal: the exact joint
    law {(U1, U2): the number of ways} over every way to share the n_ref + n_first + n_second ranks between the
    reference, the first machine and the second machine. U1 counts the pairs (first machine, reference) where the
    first machine's rank is the lower one, U2 the same for the second machine."""
    law = {}
    ranks = list(range(n_ref + n_first + n_second))
    for ref in itertools.combinations(ranks, n_ref):
        others = [v for v in ranks if v not in set(ref)]
        beats = [sum(1 for r in ref if v < r) for v in others]  # the reference runs each other rank is below
        whole = sum(beats)
        for first in itertools.combinations(range(len(others)), n_first):
            u1 = sum(beats[i] for i in first)
            key = (u1, whole - u1)
            law[key] = law.get(key, 0) + 1
    return law


def joint_null_law_slow(n_ref, n_first, n_second):
    """The same law counted pair by pair, without any shortcut (for small sizes: the tests compare both)."""
    law = {}
    ranks = list(range(n_ref + n_first + n_second))
    for ref in itertools.combinations(ranks, n_ref):
        rest = [v for v in ranks if v not in ref]
        for first in itertools.combinations(rest, n_first):
            second = [v for v in rest if v not in first]
            key = (int(u_statistic(first, ref)), int(u_statistic(second, ref)))
            law[key] = law.get(key, 0) + 1
    return law


def false_confirmation(n_ref, n_first, n_second, t_first, t_second):
    """Without effect: (the chance that the first test concludes at t_first, the chance that the second one then
    concludes at t_second too, given the first), both exact (Fractions)."""
    law = joint_null_law(n_ref, n_first, n_second)
    total = sum(law.values())
    first = sum(ways for (u1, _), ways in law.items() if u1 >= t_first)
    both = sum(ways for (u1, u2), ways in law.items() if u1 >= t_first and u2 >= t_second)
    return Fraction(first, total), Fraction(both, first) if first else None


def _counts(values, what):
    out = list(values)
    if any(type(x) is not int or x < 0 for x in out):
        raise Refused("%s: not whole, non-negative counts: %r" % (what, out))
    return out


def mann_whitney_exact(fewer, than, purpose="candidate"):
    """The test of the question "does `fewer` have fewer slow requests than `than`?" (one-sided, an equal pair
    counting one half), judged by the threshold written for the purpose ("candidate" or "confirmation") and the sizes.
    Refused with fewer than four runs on a side, for sizes without a written threshold, and for values that are not
    counts. Returns U, the pairs, the threshold, whether the test concludes, the equal pairs, and the exact chance of
    reaching the threshold without effect and without equal counts."""
    if purpose not in THRESHOLDS:
        raise Refused("unknown purpose %r: %s" % (purpose, " or ".join(sorted(THRESHOLDS))))
    a, b = _counts(fewer, "the side asked to have fewer"), _counts(than, "the other side")
    if len(a) < MIN_RUNS or len(b) < MIN_RUNS:
        raise Refused("the test is not done with fewer than %d runs on a side (%d against %d)" % (MIN_RUNS, len(a),
                                                                                                  len(b)))
    threshold = THRESHOLDS[purpose].get((len(a), len(b)))
    if threshold is None:
        raise Refused("no %s threshold is written for %d runs against %d" % (purpose, len(a), len(b)))
    u = u_statistic(a, b)
    return {"purpose": purpose, "n_fewer": len(a), "n_than": len(b), "u": u, "u_text": u_text(u),
            "pairs": len(a) * len(b), "threshold": threshold, "concludes": u >= threshold,
            "equal_pairs": sum(1 for x in a for y in b if x == y),
            "chance_without_effect": null_tail(len(a), len(b), threshold)}


def u_text(u):
    """U as it is written: "21", or "20.5" for a half."""
    return str(u.numerator) if u.denominator == 1 else "%d.5" % (u.numerator // 2)


class Ledger:
    """The questions of the tests, each fixed from the names of its two sides before any count is read."""

    def __init__(self):
        self._fixed = {}  # {the two names: (the side asked to have fewer, the other side)}
        self._reading = False
        self.tests = []  # every test run, in order: (fewer, than, the result)

    def fix(self, fewer, than):
        """Fixes the question "does `fewer` have fewer slow requests than `than`?" between two named sides. Refused
        once the ledger has read a count, and when the opposite question is already fixed."""
        if fewer == than:
            raise Refused("a side is not tested against itself: %r" % (fewer,))
        if self._reading:
            raise Refused("the direction of a test is fixed before the counts are read: %r against %r comes after a "
                          "count was read" % (fewer, than))
        key = frozenset((fewer, than))
        if self._fixed.get(key, (fewer, than)) != (fewer, than):
            raise Refused("the opposite question is already fixed between %r and %r" % (fewer, than))
        self._fixed[key] = (fewer, than)

    def fixed(self, fewer, than):
        """Whether exactly this question was fixed."""
        return self._fixed.get(frozenset((fewer, than))) == (fewer, than)

    def test(self, fewer, than, counts_fewer, counts_than, purpose="candidate"):
        """Runs the test of a fixed question on the counts of its two sides. Refused when this question was not
        fixed before (never fixed, or fixed the other way: a direction chosen after reading)."""
        if not self.fixed(fewer, than):
            other = self._fixed.get(frozenset((fewer, than)))
            raise Refused("the direction of the test between %r and %r was not fixed before the counts were read%s"
                          % (fewer, than, "" if other is None else
                             ": the question fixed asks whether %r has fewer than %r" % other))
        self._reading = True
        result = mann_whitney_exact(counts_fewer, counts_than, purpose)
        self.tests.append((fewer, than, result))
        return result
