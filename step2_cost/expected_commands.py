"""serve-ladder step2_cost: what the run folders recorded of the commands, for test_commands.py. For each container's
run folder, it writes expected_commands.json into that container's folder of the publishable copy (made before by
public_copy.py): for each block of kind search, margin or exit (the blocks of the copy), in the order of the
schedule, its folder in the copy (its name: its kind and its rank among the blocks of that kind,
summarize_cost.block_names), its kind, its gap, whether it ran, and, when it ran: each server's options (the
"non-default args" line of its log: vLLM's reading of its command), the router (its "Starting router" line: address,
workers, policy), and each level of kind search or long, in order (the fields of EXPECTED_LEVEL, its text set: place,
file, md5; and the client's command, the first line of its log, with the interpreter written {python} and the block's
result folder {block}: they name the container's own paths). The warm-up level is not written (it counts for
nothing). A level that does not count (late or failed) is refused: it has no verdict for the test to give. Nothing
else of the run folders is written.
Usage: python3 -I -B expected_commands.py <container 1 run folder> [<container 2> ...] <the copy>
       (prints what it wrote; exit code 0 if written)
"""
import ast
import json
import os
import re
import sys


sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import summarize_cost as sc  # noqa: E402  (the blocks' names and their folders in the copy)


def refuse(message):
    raise SystemExit("expected_commands.py: " + message)


def _load(path):
    with open(path) as f:
        return json.load(f)


COMMANDS = "expected_commands.json"  # read by test_commands.py
KINDS = ("search", "margin", "exit")  # the blocks of the copy (public_copy.py)
EXPECTED_LEVEL = ("name", "kind", "traffic", "sec_multiplier", "seconds", "num_prompts", "holds")
COUNTED_KINDS = ("search", "long")  # the levels a block counts (the warm-up does not)
ARGS_LINE = re.compile(r"non-default args: (\{.*\})\s*$")
ROUTER_LINE = re.compile(r"Starting router on (\S+) \| mode: Regular \{ worker_urls: \[([^\]]*)\] \} \| policy: (\w+)")
ANSI = re.compile(r"\x1b\[[0-9;]*m")
RESULT_DIR = re.compile(r" --result-dir (\S+) ")


def recorded_command(path, block_name, where):
    """The client's command, the first line of its log ("$ " and the command), with the interpreter written {python}
    and the block's result folder written {block} (they name the container's own paths, not the level)."""
    with open(path, errors="replace") as f:
        first = f.readline().rstrip("\n")
    python, sep, rest = first[2:].partition(" -c ")
    m = RESULT_DIR.search(rest)
    if not first.startswith("$ ") or not sep or not m or m.group(1).rstrip("/").split("/")[-1] != block_name:
        refuse("%s: the client's log does not start with its command" % where)
    return "{python} -c " + rest[:m.start(1)] + "{block}" + rest[m.end(1):]


def recorded_servers(src, name, copies, where):
    """Each server's options as vLLM read them: the "non-default args" line of its log."""
    out = []
    for i in range(copies):
        with open(os.path.join(src, name, "server_%d.log" % i), errors="replace") as f:
            found = [ARGS_LINE.search(line) for line in f]
        found = [m for m in found if m]
        if len(found) != 1:
            refuse("%s: server_%d.log has %d option lines, not one" % (where, i, len(found)))
        out.append(ast.literal_eval(found[0].group(1)))
    return out


def recorded_router(src, name, where):
    """The router's address, workers and policy: its "Starting router" line."""
    with open(os.path.join(src, name, "router.log"), errors="replace") as f:
        found = [ROUTER_LINE.search(ANSI.sub("", line)) for line in f]
    found = [m for m in found if m]
    if len(found) != 1:
        refuse("%s: router.log has %d start lines, not one" % (where, len(found)))
    m = found[0]
    return {"address": m.group(1), "workers": re.findall(r'"([^"]+)"', m.group(2)), "policy": m.group(3)}


def expected_commands(src, state, settings):
    """expected_commands.json: what the run folder recorded, for each block copied (see the docstring)."""
    blocks = []
    kept = sc.block_names(settings["schedule"], KINDS)
    for b, block in kept.items():
        spec = settings["schedule"][b]
        name = "block_%02d_%s" % (b, spec["setup"])  # the block's folder in the run folder
        entry = {"folder": sc.block_folder(block, spec["setup"]), "kind": spec["kind"], "gap": bool(spec.get("gap")),
                 "ran": b in state.get("blocks_done", [])}
        if entry["ran"]:
            where = "%s/%s" % (state["run_id"], name)
            summary = _load(os.path.join(src, name, "summary.json"))
            copies = settings["setups"][spec["setup"]]["copies"]
            entry["servers"] = recorded_servers(src, name, copies, where)
            entry["router"] = recorded_router(src, name, where) if copies > 1 else None
            entry["levels"] = []
            for lv in summary["steps"]["levels"]:
                if lv.get("kind") not in COUNTED_KINDS:
                    continue
                if lv.get("holds") is None:
                    refuse("%s/%s: a level that does not count (late or failed): it has no verdict for "
                           "test_commands.py to give" % (where, lv["name"]))
                ts = lv.get("text_set")
                entry["levels"].append(dict(
                    {k: lv[k] for k in EXPECTED_LEVEL},
                    text_set={k: ts[k] for k in ("place", "file", "md5")} if ts else None,
                    command=recorded_command(os.path.join(src, name, "client_%s.log" % lv["name"]), name,
                                             "%s/%s" % (where, lv["name"]))))
        blocks.append(entry)
    return {"run_id": state["run_id"], "blocks": blocks}


def main():
    if len(sys.argv) < 3:
        refuse("usage: expected_commands.py <container 1 run folder> [<container 2> ...] <the copy>")
    copy, done = sys.argv[-1], []
    for src in sys.argv[1:-1]:
        state, settings = _load(os.path.join(src, "state.json")), _load(os.path.join(src, "settings.json"))
        out = os.path.join(copy, state["run_id"])
        if not os.path.isdir(out) or os.path.exists(os.path.join(out, COMMANDS)):
            refuse("%s: no folder of this container in the copy, or its %s written already" % (out, COMMANDS))
        with open(os.path.join(out, COMMANDS), "w") as f:
            json.dump(expected_commands(src, state, settings), f, indent=1, sort_keys=True)
            f.write("\n")
        done.append(os.path.join(state["run_id"], COMMANDS))
    print(json.dumps(done))


if __name__ == "__main__":
    main()
