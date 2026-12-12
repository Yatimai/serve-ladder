"""serve-ladder step4_remedies/reading4: routing_choices.py, the control K of a run behind the router's rule kv_aware:
did the router choose a copy for every request of a level while counting that request's tokens? It reads what the
launcher recorded for each judged level (modal_remedies.py, point 8: router_kv, the count of the router's "KV prefix
decision" lines written during the level, per outcome and per copy; router_lines, its warning and error lines) and
judges nothing else: neither a load nor a limit.

Usage: PYTHONDONTWRITEBYTECODE=1 python3 -I -B routing_choices.py <run folder>
Prints one line per level and the verdict; exit code 0 when K holds on every judged level of the blocks that count,
1 when it fails on one or when every judged level is in a block set aside, 2 when the folder is refused (not a run
under kv_aware, nothing to read).

K holds on a level of n requests when:
  K1  the router wrote at least n choices and at most n + EXTRA (the client sends EXTRA = 4 requests beside a level's
      own, through the router: step 2's router counted n + 4 selections on every level of the chunks' runs);
  K2  at least n of them have the outcome "unverified_identity": the choice counted the request's tokens and credited
      no prefix (the copies' identity is not verified under vLLM 0.34.0, which has no /get_server_info). At most
      EXTRA choices then have another outcome ("missing_tokens": a request without its tokens; "prefix_cost",
      "sticky_hit", "cache_salt", "unverified_model"), as many as the client's extra requests; K does not tell
      which requests got them.
Written beside, never judged: the share of the choices and of the tokens sent to each copy; the tokens the router
counted against the tokens the client recorded for the level (the two programs may count a request's tokens
differently); the number of the router's warning and error lines the launcher kept (200 at most).
A warm-up level carries no record and is not judged; every other level is, also one the launcher did not judge and
ran again (late client, freeze). A block whose folder was set aside (its first, failed attempt) is printed and does
not count in the verdict; a block that failed twice or was cut is judged like any other.
"""
import json
import os
import sys

POLICY = "kv_aware"
EXTRA = 4  # the requests the client sends beside a level's own
COUNTED = "unverified_identity"  # the outcome of a choice that counted the request's tokens, without a prefix credit
SET_ASIDE = ".failed-"  # in the name of the folder of a block's first, failed attempt


class Refused(Exception):
    """The folder is not read."""


def load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def judge(n, record):
    """K on a level of n requests, from its record router_kv: (holds, why not)."""
    if not isinstance(record, dict) or not isinstance(record.get("decisions"), int):
        return False, "no record of the router's choices"
    d, counted = record["decisions"], (record.get("outcomes") or {}).get(COUNTED, 0)
    if d < n:
        return False, "K1: %d choices for %d requests" % (d, n)
    if d > n + EXTRA:
        return False, "K1: %d choices, more than the %d requests and the client's %d" % (d, n, EXTRA)
    if counted < n:
        return False, "K2: %d choices counted the request's tokens, for %d requests" % (counted, n)
    return True, None


def shares(record):
    """Per copy, its share of the choices and of the tokens, in percent (None when nothing was counted)."""
    workers = (record or {}).get("workers") or {}
    choices = sum(w["decisions"] for w in workers.values())
    tokens = sum(w["input_tokens"] for w in workers.values())
    return {url: {"choices_pct": round(100.0 * w["decisions"] / choices, 1) if choices else None,
                  "tokens_pct": round(100.0 * w["input_tokens"] / tokens, 1) if tokens else None}
            for url, w in sorted(workers.items())}


def read_run(folder):
    """The judged levels of a run under kv_aware: [{"block", "set_aside", "level", "kind", "requests", "record",
    "holds", "why", "shares", "router_tokens", "new_tokens", "client_tokens", "router_lines"}]."""
    settings = load(os.path.join(folder, "settings.json"))
    policy = (settings.get("router") or {}).get("policy")
    if policy != POLICY:
        raise Refused("the run's router runs %s, not %s: there is no choice line to read" % (policy, POLICY))
    out = []
    for name in sorted(os.listdir(folder)):
        path = os.path.join(folder, name, "summary.json")
        if not name.startswith("block_") or not os.path.exists(path):
            continue
        for lv in load(path)["steps"]["levels"]:
            if lv.get("role") == "warmup":
                continue
            record = lv.get("router_kv")
            holds, why = judge(lv["num_prompts"], record)
            workers = (record or {}).get("workers") or {}
            result = os.path.join(folder, name, lv["name"] + ".json")
            client = load(result).get("total_input_tokens") if os.path.exists(result) else None
            out.append({"block": name, "set_aside": SET_ASIDE in name, "level": lv["name"], "kind": lv.get("kind"),
                        "requests": lv["num_prompts"], "record": record, "holds": holds, "why": why,
                        "shares": shares(record),
                        "router_tokens": sum(w["input_tokens"] for w in workers.values()),
                        "new_tokens": sum(w["new_prefill_tokens"] for w in workers.values()),
                        "client_tokens": client, "router_lines": len(lv.get("router_lines") or [])})
    if not out:
        raise Refused("no judged level in %s" % folder)
    return out


def describe(levels):
    out = []
    for lv in levels:
        record = lv["record"] or {}
        out.append("%s %s (%s, %d requests)%s: K %s; choices %s, outcomes %s; per copy %s; tokens: router %d (new to "
                   "read %d), client %s; router warning and error lines: %d" % (
                       lv["block"], lv["level"], lv["kind"], lv["requests"],
                       ", set aside" if lv["set_aside"] else "",
                       "holds" if lv["holds"] else "FAILS (%s)" % lv["why"], record.get("decisions"),
                       record.get("outcomes"), lv["shares"], lv["router_tokens"], lv["new_tokens"],
                       lv["client_tokens"], lv["router_lines"]))
    counted = [lv for lv in levels if not lv["set_aside"]]
    failed = [lv for lv in counted if not lv["holds"]]
    out.append("K: %d judged levels in the blocks that count, %d fail%s" % (
        len(counted), len(failed), "" if not failed else ": " + ", ".join(
            "%s %s" % (lv["block"], lv["level"]) for lv in failed)))
    return out, not failed and bool(counted)


def main(argv):
    if len(argv) != 1:
        print("usage: python3 -I -B routing_choices.py <run folder>")
        return 2
    try:
        lines, ok = describe(read_run(argv[0]))
    except (Refused, OSError, KeyError, ValueError, TypeError) as e:
        print("routing_choices.py: refused: %s: %s" % (type(e).__name__, e))
        return 2
    print("\n".join(lines))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
