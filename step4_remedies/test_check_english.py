"""step4_remedies: the tests of check_english.py (the English guard), on this folder as it is, on step 4's settings as
make_step4_settings.py writes them, and on small fabricated folders where a French word is planted.

Usage: PYTHONDONTWRITEBYTECODE=1 python3 -I -B test_check_english.py <empty work dir>
Prints one line per check ("ok" or "FAILED"), then one line per defect planted in the guard itself ("seen" or
"MISSED"); exit code 0 when every check holds and every planted defect is seen.

1. As it is: no French word in this folder nor in the nine settings files; the launcher holds the guard among its
   frozen files and calls it in prepare(); every exception of the guard's closed list is needed (without it, a word is
   found) and names a file that is there.
2. Planted in a fabricated folder, each seen at its place: a French word in a file's name, in a folder's name, in a
   name of the code (a variable, an argument, an attribute, a function, an import), in a string, in a byte string, in
   a docstring, in a comment; an accent; a French key and a French string in a settings file; a file that is not
   text; a Python file that cannot be parsed. The text of an exception is refused as a name of the code, as a file's
   name and in another file than its own. Controls that must pass: English words; the vendored folder and a
   __pycache__ folder are not read.
3. Planted in the guard itself (a change of its text, loaded as a module): each must make a check of part 2 fail.
Every French word of this file is written backwards, and its accent built by its number, so that the file itself
passes the guard.
"""
import importlib.util
import json
import os
import shutil
import sys
import types

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import check_english  # noqa: E402
import make_step4_settings  # noqa: E402

GUARD = os.path.join(HERE, "check_english.py")
TRIAL, STATE, SIZE, CHUNKS, KIND2 = ("iasse"[::-1], "tate"[::-1], "elliat"[::-1], "xuaecrom"[::-1],
                                     "etnierpme"[::-1])
E_ACUTE = chr(233)  # built here: this file holds no accent
ACCENT = "r%sglage" % E_ACUTE
RESULTS, QUIET = [], [False]


def check(name, ok, *details):
    RESULTS.append((name, bool(ok)))
    if not QUIET[0]:
        print("%-118s %s %s" % (name[:118], "ok" if ok else "FAILED", " ".join(str(d)[:160] for d in details)))


def put(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


def folder(work, name, files, settings=None):
    """A fabricated step-4 folder: {path from it: text}; returns its path and the paths of its settings files."""
    base = os.path.join(work, name, "step4_remedies")
    clean = {"freeze4.py": '"""The freeze rule."""\nSILENCE_MS = 300.0  # a silence\n\n\ndef signs(level):\n'
                           '    return {"verdict": None}\n',
             "modal_remedies.py": 'KINDS = ("warmup", "%s")  # step 2\'s kinds\n' % KIND2,
             "reading4/rules.py": "GRID = (13.3, 11.2)\n",
             "vllm_v0.34.0/toy_proxy_server.py": "# a vendored file\n"}
    clean.update(files)
    for rel, text in clean.items():
        if isinstance(text, bytes):
            os.makedirs(os.path.dirname(os.path.join(base, rel)), exist_ok=True)
            with open(os.path.join(base, rel), "wb") as f:
                f.write(text)
        else:
            put(os.path.join(base, rel), text)
    paths = []
    for k, doc in enumerate(settings or []):
        paths.append(os.path.join(work, name, "settings_%d.json" % k))
        put(paths[-1], json.dumps(doc))
    return base, paths


def suite(ce, work):
    n = [0]
    # the guard's own list of exceptions is empty: the mechanism is tried with a fabricated one
    ce.EXCEPTIONS = {"modal_remedies.py": [(KIND2, "a fabricated exception, to try the mechanism")], "<settings>": []}

    def found(files, settings=None):
        n[0] += 1
        base, paths = folder(work, "case_%02d" % n[0], files, settings)
        return ce.french_in(base, paths)

    def one(hits, place, where, word):
        return len(hits) == 1 and hits[0].startswith(place) and ": %s: %s " % (where, word) in hits[0]

    check("control: a fabricated folder in English, with the vendored folder and a settings file: nothing found",
          found({}, [{"name": "step4-size", "trace": "/traces/a.jsonl"}]) == [])
    check("control: the vendored folder is not read, even with a French word in it",
          found({"vllm_v0.34.0/toy_proxy_server.py": "%s = 1  # %s\n" % (STATE, ACCENT)}) == [])
    hits = found({"%s_machine.py" % STATE: "X = 1\n"})
    check("a French word in a file's name is seen", one(hits, "%s_machine.py:0:" % STATE, "file name", STATE), hits)
    hits = found({"%s4/rules.py" % SIZE: "X = 1\n"})
    check("a French word in a folder's name is seen", one(hits, "%s4/rules.py:0:" % SIZE, "file name", SIZE), hits)
    for label, text, line in (
            ("a variable", "%s = 1\n" % STATE, 1), ("a variable in capitals", "%s = 1\n" % STATE.upper(), 1),
            ("a part of a name", "step4_%s_2 = 1\n" % STATE, 1), ("a name cut at its capitals", "my%sFile = 1\n"
                                                                    % STATE.capitalize(), 1),
            ("an argument", "def f(%s=1):\n    return 2\n" % STATE, 1), ("a function", "def %s():\n    return 2\n"
                                                                          % STATE, 1),
            ("an attribute", "import os\nos.%s = 1\n" % STATE, 2), ("an import", "import %s\n" % STATE, 1),
            ("a keyword argument", "print(1, %s=2)\n" % STATE, 1), ("a class", "class %s:\n    X = 1\n"
                                                                    % STATE.capitalize(), 1)):
        hits = found({"freeze4.py": text})
        check("a French word in a name of the code is seen: %s" % label, one(hits, "freeze4.py:%d:" % line, "name",
                                                                             STATE), hits)
    hits = found({"freeze4.py": 'X = "step4-%s-%s.json"\n' % (TRIAL, CHUNKS)})
    check("French words in a string are seen, each one", len(hits) == 2 and all(": string: " in h for h in hits)
          and {h.split(": string: ")[1].split(" ")[0] for h in hits} == {TRIAL, CHUNKS}, hits)
    hits = found({"freeze4.py": 'X = b"the %s"\n' % STATE})
    check("a French word in a byte string is seen", one(hits, "freeze4.py:1:", "string", STATE), hits)
    check("control: a __pycache__ folder is not read", found({"__pycache__/%s.pyc" % STATE: b"\xff\x00",
                                                               "reading4/__pycache__/x.pyc": b"\xff"}) == [])
    hits = found({"freeze4.py": '"""The rule of the %s."""\nX = 1\n' % STATE})
    check("a French word in a docstring is seen", one(hits, "freeze4.py:1:", "string", STATE), hits)
    hits = found({"freeze4.py": "X = 1  # the %s of the machine\n" % STATE})
    check("a French word in a comment is seen", one(hits, "freeze4.py:1:", "comment", STATE), hits)
    hits = found({"freeze4.py": "X = 1  # the %s\n" % ACCENT})
    check("an accent in a comment is seen, whatever the word", one(hits, "freeze4.py:1:", "comment", E_ACUTE), hits)
    hits = found({"freeze4.py": 'X = "caf%s"\n' % E_ACUTE})
    check("an accent in a string is seen", one(hits, "freeze4.py:1:", "string", E_ACUTE), hits)
    hits = found({}, [{"name": "step4-size", "%s_s" % STATE: 3}])
    check("a French key in a settings file is seen", len(hits) == 1 and ": key: %s " % STATE in hits[0], hits)
    hits = found({}, [{"name": "step4-%s" % SIZE}])
    check("a French string in a settings file is seen", len(hits) == 1 and ": string: %s " % SIZE in hits[0], hits)
    hits = found({}, [{"setups": {"a": {"args": ["--x", {"deep": "%s" % CHUNKS}]}}}])
    check("a French string deep in a settings file is seen", len(hits) == 1 and ": string: %s " % CHUNKS in hits[0],
          hits)
    hits = found({"notes.txt": "the %s of the run\n" % STATE})
    check("a French word in a file that is neither Python nor JSON is seen", one(hits, "notes.txt:0:", "text",
                                                                                STATE), hits)
    hits = found({"blob.py": b"\xff\xfe\x00"})
    check("a file that is not text is refused", len(hits) == 1 and "cannot be read as text" in hits[0], hits)
    hits = found({"broken.py": "def f(:\n    %s = 1\n" % STATE})
    check("a Python file that cannot be parsed is said, and its text is read",
          len(hits) == 2 and "cannot be parsed" in hits[0] and ": text: %s " % STATE in hits[1], hits)
    # the exceptions: an exact text, in the strings and comments of its own file only
    check("control: the text of an exception passes in a string of its own file",
          found({"modal_remedies.py": 'K = "%s"  # the kind "%s"\n' % (KIND2, KIND2)}) == [])
    hits = found({"modal_remedies.py": "%s = 1\n" % KIND2})
    check("the text of an exception is refused as a name of the code", one(hits, "modal_remedies.py:1:", "name",
                                                                           KIND2), hits)
    hits = found({"freeze4.py": 'K = "%s"\n' % KIND2.replace("e", "E", 1).lower()})
    check("the text of an exception is refused in a file where step 4 has no need of it",
          one(hits, "freeze4.py:1:", "string", KIND2), hits)
    hits = found({"%s.py" % KIND2: "X = 1\n"})
    check("the text of an exception is refused as a file's name", one(hits, "%s.py:0:" % KIND2, "file name", KIND2),
          hits)
    hits = found({}, [{"trace": "/%s/a.jsonl" % CHUNKS}])
    check("a settings file gets its own exceptions only", len(hits) == 1 and ": string: %s " % CHUNKS in hits[0], hits)


def as_it_is(work):
    """Part 1: the real folder and the settings make_step4_settings.py writes."""
    out = os.path.join(work, "settings")
    os.makedirs(out)
    saved = sys.stdout
    sys.stdout = open(os.devnull, "w")
    try:
        make_step4_settings.main(["make_step4_settings.py", os.path.join(HERE, "..", "settings", "step3-base.json"),
                                  out, "--chunk-size", "1024"])
    finally:
        sys.stdout.close()
        sys.stdout = saved
    written = sorted(os.listdir(out))
    check("make_step4_settings.py writes its nine settings files, under English names",
          written == ["step4-chunks.json", "step4-mtp.json", "step4-routing.json", "step4-separation.json",
                      "step4-size.json", "step4-trial-chunks.json", "step4-trial-mtp.json", "step4-trial-routing.json",
                      "step4-trial-separation.json"], written)
    hits = check_english.french_in(HERE, [os.path.join(out, f) for f in written])
    check("this folder as it is and the nine settings files: no French word", hits == [], hits[:5])
    names = set()
    for d, dirs, files in os.walk(HERE):
        dirs[:] = [x for x in dirs if x != check_english.VENDORED]
        names.update(os.path.relpath(os.path.join(d, f), HERE).replace(os.sep, "/") for f in files)
    absent = sorted(set(check_english.EXCEPTIONS) - names - {"<settings>"})
    check("every file the exceptions name is there", absent == [], absent)
    spare = []
    real = check_english.EXCEPTIONS
    try:
        for name, entries in real.items():
            for k in range(len(entries)):
                check_english.EXCEPTIONS = {x: [e for j, e in enumerate(es) if (x, j) != (name, k)]
                                            for x, es in real.items()}
                if not check_english.french_in(HERE, [os.path.join(out, f) for f in written]):
                    spare.append("%s: %s" % (name, entries[k][0]))
    finally:
        check_english.EXCEPTIONS = real
    check("every exception is needed: without it a French word is found", spare == [], spare)
    check("every exception says why, and is filed under an English name",
          all(len(e) == 2 and len(e[1]) > 20 for es in real.values() for e in es)
          and not any(check_english.french(name) for name in real))
    with open(os.path.join(HERE, "launch_remedies.py"), encoding="utf-8") as f:
        launcher = f.read()
    body = launcher.split("def prepare(", 1)[1].split("\ndef ", 1)[0]
    frozen = launcher.split("FROZEN = ", 1)[1].split("\nKINDS4", 1)[0]
    check("the launcher calls the guard in prepare(), on its folder and on the settings file, and refuses",
          "check_english.french_in(" in body and "[settings_path]" in body and 'raise SystemExit("refused: French' in
          body and '"step4_remedies/check_english.py"' in frozen)


PLANTS = [
    ("the list of French words emptied", '    """.split())\n\n# the closed list of exceptions',
     '    """.split()) & frozenset()\n\n# the closed list of exceptions'),
    ("the names of the code not read", '                hits += [(line, "name", w, value) for w in french(value)]\n'
     "        if isinstance(node, (ast.Global", "                pass\n        if isinstance(node, (ast.Global"),
    ("the strings not read", "and not (guard and id(node) in own):", "and False:"),
    ("the comments not read", "        if tok.type == tokenize.COMMENT:", "        if False:"),
    ("the byte strings not read", "isinstance(node.value, bytes):  # its ASCII letters, as a string's", "False:"),
    ("a __pycache__ folder read", ' and x != "__pycache__")', ")"),
    ("the accents not looked for", "if ord(m.group(0)) > 127]", "if False]"),
    ("the files' names not read", '    hits = [(0, "file name", w, name) for w in french(name)]', "    hits = []"),
    ("the settings' keys not read",
     '                hits.extend((0, "key", w, _around(k)) for w in french(k, allowed))\n', ""),
    ("the settings files not read", "    for path in settings:", "    for path in ():"),
    ("the vendored folder read", "if not (d == folder and x == VENDORED) and", "if"),
    ("an exception applied to the names of the code",
     '                hits += [(line, "name", w, value) for w in french(value)]\n'
     "        if isinstance(node, (ast.Global",
     '                hits += [(line, "name", w, value) for w in french(value, allowed)]\n'
     "        if isinstance(node, (ast.Global"),
    ("an exception applied to every file", "            allowed = [exact for exact, _ in EXCEPTIONS.get(name, [])]",
     "            allowed = [exact for es in EXCEPTIONS.values() for exact, _ in es]"),
    ("a file that is not text passes",
     '        return hits + [(0, "file", type(e).__name__, "cannot be read as text")]', "        return hits"),
    ("a name is not cut at its capitals", "for w in CAPITAL.split(run)]", "for w in [run]]"),
    ("only the first French word of a text is said", "    return found\n\n\ndef _around",
     "    return found[:1]\n\n\ndef _around"),
]


def planted(old, new):
    with open(GUARD, encoding="utf-8") as f:
        src = f.read()
    assert src.count(old) == 1, "the planted defect's place is found %d times: %r" % (src.count(old), old[:60])
    mod = types.ModuleType("check_english_planted")
    mod.__file__ = GUARD
    exec(compile(src.replace(old, new), GUARD, "exec"), mod.__dict__)
    return mod


def main(argv):
    if len(argv) != 1 or not os.path.isdir(argv[0]) or os.listdir(argv[0]):
        print("usage: python3 -I -B test_check_english.py <empty work dir>")
        return 2
    work = argv[0]
    as_it_is(work)
    suite(check_english, os.path.join(work, "real"))
    failed = [name for name, ok in RESULTS if not ok]
    print("\nchecks: %d, failed: %d" % (len(RESULTS), len(failed)))
    missed = []
    for k, (label, old, new) in enumerate(PLANTS):
        del RESULTS[:]
        QUIET[0] = True
        try:
            suite(planted(old, new), os.path.join(work, "planted_%02d" % k))
            broken = [name for name, ok in RESULTS if not ok]
        except Exception as e:  # noqa: BLE001  (a planted defect that crashes the guard is seen too)
            broken = ["crash: %s: %s" % (type(e).__name__, e)]
        QUIET[0] = False
        if not broken:
            missed.append(label)
        print("%s planted defect: %s%s" % ("seen  " if broken else "MISSED", label, " (%d checks fail, first: %s)" % (
            len(broken), broken[0][:90]) if broken else ""))
    print("\nplanted defects: %d, seen: %d, missed: %d" % (len(PLANTS), len(PLANTS) - len(missed), len(missed)))
    return 1 if failed or missed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
