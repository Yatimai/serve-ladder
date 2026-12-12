"""serve-ladder, step 1: the rule written before the measure, computed from the files of one pass of NVIDIA's tool.

A pass folder (written by modal_nemo_eval.py, then copied from the volume) holds:
  pass.json                       what the container recorded for this pass: its kind, whether it is a trial, the
                                  question limit, the server (vllm or fake) with the paths of its log and of the
                                  kernels found with stochastic rounding, the dataset checks, each launch's exit code,
                                  the draw of MMLU-Pro's second sample, the mean number of requests running;
  launches/<name>/tool.log        the tool's own log (nemo-evaluator, NeMo Skills, the relay);
  launches/<name>/out/            the tool's output folder: eval-results/<benchmark>/output*.jsonl and metrics.json,
                                  results.yml.
The settings are the run's copy (settings.json in the run folder), so the rule is the one the run carried.

The rule:
  - every score is computed again from the graded answers, one by one, and must equal the tool's (metrics.json, and
    results.yml when PyYAML is there) within 0.001 point, else the pass is a reading failure;
  - MMLU-Pro: pass@1 of seed 0 over its questions; its standard error e from the second sample (seed 1 on 2,000
    questions drawn with a written seed): D = the questions graded differently by the two seeds,
    e = 100 * sqrt(D / (2 * n_second * n_main)), that is 100 * sqrt(D / (4000 * 12032)) at the measure;
  - GPQA (8 repeats): pass@1[avg-of-8]; e = (100 / n) * sqrt(sum over questions of k (8 - k) / 448), k the right
    answers among the 8 of a question (k (8 - k) / 56 estimates p (1 - p) without bias; / 8 for the mean);
  - a judged test (MMLU-Pro, GPQA) is reproduced if |d| < 2 * sqrt(2) * e, d = ours - NVIDIA's, on unrounded
    values; a net loss is d < 0 with |d| > 2 * allowed (then step 2 waits for a decision);
  - IFBench gets no verdict: its strict and loose prompt-level scores (pass@1[avg-of-8]) are published with
    their own e (same formula, k counted with each score's meaning of right); its observation applies only if
    both judged tests are reproduced, exactly one of the two scores lies within 2 * sqrt(2) * e of 73.30, and the
    other lies on the side its sentence names; its sentence never
    says "probably": it gives both readings;
    the guard: our loose score is never below our strict one, so if each lies below 73.30 by more
    than its own width, the logs are read, and if the loose one lies below by more than twice
    its width, step 2 waits for a decision; the tool's own standard error is published for GPQA only (for
    IFBench the tool mixes its two scores into one figure);
  - the pass is valid only if: the server ran with the expected options (its "non-default args" line) and a
    kernel compiled with stochastic rounding (cvt.rs) was found; the datasets are the frozen ones; every expected
    answer exists and none ended in error (an answer cut at the token limit is not an error: it counts wrong); the
    tool wrote its scores and our computation finds them again; MMLU-Pro's second sample exists. Otherwise nothing of
    the pass is published (the numbers are kept for the diagnosis only);
  - the requests the tool sent again, counted on the server's side by the container (pass.json server_requests: the
    requests the server finished during the pass minus the answers written), are kept as an internal check, never
    published, and a retry that ended well is not an error.
A trial pass (stage 0, the dry run's E2, the resume tests) runs the same rule on a few questions: its verdict has no
value, only its checks count.
The sentences are the settings' templates, frozen before the measure, with the five changes
made after it: {gap} of IFBench's
observation is the distance between NVIDIA's figure and our other score (observation_gap), and the four others are
texts (AMENDED_TEXTS, applied by phrases()); the run's settings keep the earlier text, what the run carried.
Nothing printed or written here holds a question: only counts, scores, hashes and the settings' sentences.
The published verdict is publishable(): the measure's verdict with the sentences changed after it, without the fields
kept for this program (INTERNAL), every string in a known field (TEXT_FIELDS); public_verdict.py writes it.
Usage (no third-party package needed; PyYAML, when present, adds the results.yml check):
  PYTHONDONTWRITEBYTECODE=1 python3 -I -B verdicts.py <pass folder> [--settings <settings.json>] [--out <verdict.json>]
"""
import hashlib
import json
import math
import os
import random
import re
import sys

SQRT2 = math.sqrt(2.0)
# the texts changed after the measure in the sentences frozen before it: (key, the earlier words, the changed words);
# phrases() writes the changed words, and stops if a template holds neither
AMENDED_TEXTS = (("main", "A score counts as reproduced when it lies within two standard errors of its difference from "
                       "NVIDIA's score, sampling noise counted on both sides.",
               "A score counts as reproduced when it differs from NVIDIA's score by less than two standard errors of "
               "the difference, sampling noise counted on both sides. All differences, allowed ranges and widths are "
               "computed before rounding."),
              ("scope", "(the benchmark has 300 prompts since April 2026)",
               "(the benchmark has had 300 prompts since April 2026)"),
              ("livecodebench", "about half of the tokens", "more than a third of the tokens"),
              ("livecodebench", "and our longest answers.", "and some of our longest answers."))
AMENDED_STATUS = "; changed after the measure (29/11), applied by verdicts.py"
# the fields this program keeps for itself, never published (dotted paths): the requests sent again (an internal
# check) and the status of the sentences (their history); publishable()
# leaves them out, and step 2's summarize_cost.py refuses a verdict that still holds them
INTERNAL = ("requests_sent_again", "phrases.status")
# the only fields of a publishable verdict that may hold a string ("*": any key; "[]": any item of a list): the
# sentences, the verdict words, the next step and the actions; any other string refuses it (it could be a question)
TEXT_FIELDS = ("pass", "next_step", "tests.*.verdict", "ifbench.observation.near", "ifbench.observation.far",
               "ifbench.observation_withheld", "ifbench.guard.action", "phrases.*", "actions.[]")
BENCH_OF = {"mmlu_pro": "mmlu-pro", "mmlu_pro_seed1": "mmlu-pro", "gpqa": "gpqa", "ifbench": "ifbench"}
OUTPUT_RS = re.compile(r"^output-rs(\d+)\.jsonl$")


class ReadError(Exception):
    pass


def _h(text):
    """A short hash of a question's text, to align files without keeping the text."""
    return hashlib.md5((text or "").encode("utf-8")).hexdigest()


def read_jsonl(path):
    """Every line of a JSONL file; a line that is not JSON (or a last line without its end of line) is an error."""
    rows = []
    with open(path, "rb") as f:
        data = f.read()
    if data and not data.endswith(b"\n"):
        raise ReadError("%s: last line has no end of line" % os.path.basename(path))
    for i, line in enumerate(data.splitlines()):
        try:
            rows.append(json.loads(line))
        except ValueError:
            raise ReadError("%s: line %d is not JSON" % (os.path.basename(path), i + 1))
    return rows


def bench_dir(pass_dir, launch):
    return os.path.join(pass_dir, "launches", launch, "out", "eval-results", BENCH_OF[launch])


def output_files(directory):
    """{"single": path or None, "rs": {seed: path}, "async": [names]} in one eval-results/<benchmark> folder."""
    found = {"single": None, "rs": {}, "async": []}
    if not os.path.isdir(directory):
        return found
    for name in sorted(os.listdir(directory)):
        m = OUTPUT_RS.match(name)
        if m:
            found["rs"][int(m.group(1))] = os.path.join(directory, name)
        elif name == "output.jsonl":
            found["single"] = os.path.join(directory, name)
        elif name.endswith(".jsonl-async"):
            found["async"].append(name)
    return found


def question_key(row, launch):
    """What identifies a question in an output line (hashed): the problem for the multiple-choice tests, the IFBench
    key and prompt for IFBench."""
    if launch == "ifbench":
        return _h("%s|%s" % (row.get("key"), row.get("prompt")))
    return _h(row.get("problem"))


def answer_record(row, launch, ok_finish):
    """The graded fields of one answer: right (for IFBench, strict and loose), its finish reason, an error flag."""
    rec = {"q": question_key(row, launch), "finish": row.get("finish_reason"),
           "tokens": row.get("num_generated_tokens")}
    rec["error"] = rec["finish"] not in ok_finish
    if launch == "ifbench":
        strict, loose = row.get("strict_eval"), row.get("loose_eval")
        if not isinstance(strict, dict) or not isinstance(loose, dict) \
                or "follow_all_instructions" not in strict or "follow_all_instructions" not in loose:
            raise ReadError("ifbench: an answer has no strict_eval or loose_eval grade")
        rec["strict"] = bool(strict["follow_all_instructions"])
        rec["loose"] = bool(loose["follow_all_instructions"])
    else:
        if "symbolic_correct" not in row:
            raise ReadError("%s: an answer has no symbolic_correct grade" % launch)
        rec["right"] = bool(row["symbolic_correct"])
    return rec


def read_launch(pass_dir, launch, seeds, ok_finish):
    """The graded answers of one launch: {seed: [records]} in file order; files per seed as NeMo Skills writes them
    (output.jsonl for a single repeat, output-rs<seed>.jsonl for several)."""
    files = output_files(bench_dir(pass_dir, launch))
    out = {"answers": {}, "async_left": files["async"], "missing_seeds": []}
    for seed in seeds:
        path = files["single"] if len(seeds) == 1 and files["single"] else files["rs"].get(seed)
        if path is None:
            out["missing_seeds"].append(seed)
            continue
        out["answers"][seed] = [answer_record(r, launch, ok_finish) for r in read_jsonl(path)]
    return out


def e_repeats(ks, repeats):
    """Standard error (points) of the mean over questions of the mean of `repeats` answers, questions fixed."""
    n = len(ks)
    if n == 0:
        return None
    denom = repeats * repeats * (repeats - 1)  # 8 * 8 * 7 = 448
    return 100.0 / n * math.sqrt(sum(k * (repeats - k) for k in ks) / denom)


def e_second_sample(disagreements, n_second, n_main):
    """MMLU-Pro's standard error (points) from the second sample: sum of p (1 - p) over the n_main questions is about
    (n_main / n_second) * D / 2, so e = 100 * sqrt(D / (2 * n_second * n_main))."""
    if not n_second or not n_main:
        return None
    return 100.0 * math.sqrt(disagreements / (2.0 * n_second * n_main))


def judge(ours, nvidia, e, k_se=2.0, net_loss_factor=2.0):
    """The comparison of a judged test, on unrounded values: reproduced if |d| < k_se * sqrt(2) * e."""
    d = ours - nvidia
    allowed = k_se * SQRT2 * e
    reproduced = abs(d) < allowed
    net_loss = d < 0 and -d > net_loss_factor * allowed
    return {"ours": ours, "nvidia": nvidia, "d": d, "e": e, "e_diff": SQRT2 * e, "allowed": allowed,
            "reproduced": reproduced, "net_loss": net_loss}


def ifbench_guard(strict, loose, e_strict, e_loose, nvidia, k_se=2.0, stop_factor=2.0):
    """IFBench's guard, on unrounded values: our loose score is never
    below our strict one (IFBench grades the loose score on eight forms of the answer, the answer itself first), so
    if each of our two scores lies below NVIDIA's by more than its own width (2 * sqrt(2) * e of that score), IFBench
    is below NVIDIA's figure whichever score NVIDIA reports: the logs are read; if the loose
    score lies below by more than twice its width, step 2 waits for a decision. A loss of the strict score alone is not
    seen (the loose one forgives a line too many at the start or the end of the answer)."""
    w_s, w_l = k_se * SQRT2 * e_strict, k_se * SQRT2 * e_loose
    below_s, below_l = nvidia - strict, nvidia - loose  # positive when ours is below NVIDIA's
    both = below_s > w_s and below_l > w_l
    stop = below_l > stop_factor * w_l
    return {"strict_below_by": below_s, "loose_below_by": below_l, "width_strict": w_s, "width_loose": w_l,
            "both_below": both, "loose_far_below": stop,
            "action": "stop before step 2" if stop else
                      "read the logs" if both else None}


def near_nvidia(ours, nvidia, e, k_se=2.0):
    """One of IFBench's scores lies near NVIDIA's figure when the judged tests' comparison would say reproduced
    (judge()'s own); no verdict comes out of it."""
    return judge(ours, nvidia, e, k_se)["reproduced"]


def observation_side_ok(near, strict, loose, width_strict, width_loose, nvidia):
    """On unrounded values: the observation's sentence names the
    side of the other score, so it is written only when that score lies there: the strict sentence ("if our setup
    scored about {gap} points above NVIDIA's") needs our loose score above NVIDIA's by more than its width; the loose
    sentence ("about {gap} points below") needs our strict score below NVIDIA's by more than its width."""
    if near == "strict":
        return loose - nvidia > width_loose
    return nvidia - strict > width_strict


def observation_gap(near, strict, loose, nvidia):
    """{gap} of the observation's sentence, the distance between NVIDIA's figure and our other score: in the
    loose sentence ("about {gap} points below"), NVIDIA's figure minus our strict score; in the strict sentence
    ("about {gap} points above"), our loose score minus NVIDIA's figure (the text frozen before the measure took our
    loose score minus our strict one)."""
    return nvidia - strict if near == "loose" else loose - nvidia


def reviewed(p):
    """The settings' sentence templates with the texts changed after the measure (AMENDED_TEXTS); a template that holds
    neither the earlier words nor the changed ones stops the program."""
    p = dict(p)
    for key, old, new in AMENDED_TEXTS:
        if new in p[key]:
            continue
        if old not in p[key]:
            raise ValueError("the settings' sentence %s holds neither the earlier words nor the changed ones: %r"
                             % (key, old))
        p[key] = p[key].replace(old, new)
    if AMENDED_STATUS not in p["status"]:
        p["status"] = p["status"] + AMENDED_STATUS
    return p


def draw_second_sample(n_main, n_second, seed):
    """The indices of MMLU-Pro's second sample: drawn without replacement with a written seed,
    sorted; the same function writes the input file in the container (nemo_eval_core.py)."""
    return sorted(random.Random(seed).sample(range(n_main), n_second))


def _metric(metrics, keys):
    cur = metrics
    for k in keys:
        if not isinstance(cur, dict) or k not in cur:
            return None
        cur = cur[k]
    return cur


def tool_scores(pass_dir, launch, bench, mode, names):
    """The tool's own scores for one launch: metrics.json (NeMo Skills) and results.yml (nemo-evaluator, when PyYAML
    is there); None where a file or a key is missing."""
    path = os.path.join(bench_dir(pass_dir, launch), "metrics.json")
    out = {"metrics_json": None, "results_yml": None, "results_yml_checked": False, "std_err_across_runs": None}
    if os.path.exists(path):
        with open(path) as f:
            metrics = json.load(f)
        out["metrics_json"] = {n: _metric(metrics, [bench, mode, n]) for n in names}
        # the tool's own standard error of a score (std_err_across_runs, a fraction: x 100 for points); kept for
        # GPQA only: for IFBench the tool mixes its strict and loose scores into one figure
        stat = _metric(metrics, [bench, mode, names[0] + "_statistics", "std_err_across_runs"])
        out["std_err_across_runs"] = stat * 100.0 if isinstance(stat, (int, float)) else None
    yml = os.path.join(pass_dir, "launches", launch, "out", "results.yml")
    out["results_yml_exists"] = os.path.exists(yml)
    try:
        import yaml  # optional: the container and the PC's system python have it
    except ImportError:
        return out
    if out["results_yml_exists"]:
        with open(yml) as f:
            res = yaml.safe_load(f) or {}
        scores = _metric(res, ["results", "tasks", bench, "metrics", mode, "scores"]) or {}
        out["results_yml"] = {n: (scores.get(n) or {}).get("value") for n in names}
        out["results_yml_checked"] = True
    return out


def _agree(ours, tool, tol):
    return ours is not None and tool is not None and abs(ours - tool) <= tol


def check_server(pass_dir, record, s):
    """Check 1: the server's options (its "non-default args" line) and the kernel with stochastic rounding."""
    server = record.get("server") or {}
    if server.get("kind") == "fake":
        return {"ok": None, "why": "fake server (stage 0): not applicable"}
    expected = s["server"]["expected_non_default_args"]
    log_path = os.path.join(pass_dir, server.get("log") or "missing")
    found = None
    if os.path.exists(log_path):
        import ast
        with open(log_path, errors="replace") as f:
            for line in f:
                m = re.search(r"non-default args: (\{.*\})\s*$", line)
                if m:
                    try:
                        found = ast.literal_eval(m.group(1))
                    except (ValueError, SyntaxError):
                        found = "unreadable"
    out = {"non_default_args_found": found is not None and found != "unreadable"}
    if isinstance(found, dict):
        out["missing_or_different"] = sorted(k for k, v in expected.items() if found.get(k) != v)
        out["unexpected"] = sorted(k for k in found if k not in expected)
    kernels_dir = os.path.join(pass_dir, server.get("cvt_rs_dir") or "missing")
    pattern = s["server"]["cvt_rs_pattern"].encode()
    hits = []
    if os.path.isdir(kernels_dir):
        for name in sorted(os.listdir(kernels_dir)):
            with open(os.path.join(kernels_dir, name), "rb") as f:
                if pattern in f.read():
                    hits.append(name)
    out["cvt_rs_files"] = len(hits)
    out["ok"] = (isinstance(found, dict) and not out["missing_or_different"] and not out["unexpected"]
                 and len(hits) > 0)
    return out


def check_datasets(record, s, trial):
    """Check 2: the dataset checks the container recorded, against the frozen values of the settings."""
    d = record.get("datasets") or {}
    frozen = s["datasets"]
    problems = []
    for name in ("gpqa", "mmlu_pro"):
        want = frozen[name].get("md5")
        got = (d.get(name) or {}).get("md5")
        if want is None:
            if not trial:
                problems.append("%s cache md5 not frozen in the settings" % name)
        elif got != want:
            problems.append("%s cache md5 differ" % name)
        if (d.get(name) or {}).get("revisions") != [frozen[name]["revision"]]:
            problems.append("%s cache revision folders differ" % name)
    if (d.get("ifbench") or {}).get("md5") != frozen["ifbench"]["md5"]:
        problems.append("ifbench file md5 differs")
    for rel, want in frozen["prepared"].items():
        got = (d.get("prepared") or {}).get(rel) or {}
        if got.get("lines") != want["lines"]:
            problems.append("%s has %s lines, not %s" % (rel, got.get("lines"), want["lines"]))
        if want.get("md5") is None:
            if not trial:
                problems.append("%s md5 not frozen in the settings" % rel)
        elif got.get("md5") != want["md5"]:
            problems.append("%s md5 differs" % rel)
    if d.get("prepared_again_same") is not True:
        problems.append("the launches' own preparation did not give the same files")
    return {"ok": not problems, "problems": problems}


def count_log_lines(path, patterns):
    if not os.path.exists(path):
        return None
    n = 0
    regex = re.compile("|".join(re.escape(p) for p in patterns))
    with open(path, errors="replace") as f:
        for line in f:
            if regex.search(line):
                n += 1
    return n


def rule(pass_dir, s=None):
    """The whole rule from the files of one pass; returns a dict with only counts, scores and verdicts."""
    if s is None:
        with open(os.path.join(os.path.dirname(os.path.abspath(pass_dir)), "settings.json")) as f:
            s = json.load(f)
    with open(os.path.join(pass_dir, "pass.json")) as f:
        record = json.load(f)
    r = s["rule"]
    trial = bool(record.get("trial"))
    limit = record.get("limit_samples")
    ok_finish = set(r["finish_reasons_ok"])
    tol = r["agreement_points"]
    k_se = r["standard_errors"]
    launches = s["tool"]["launches"]
    out = {"pass": record.get("kind"), "trial": trial, "limit_samples": limit, "checks": {}, "tests": {},
           "reading_errors": []}

    def expected_n(full):
        return min(full, limit) if limit else full

    # check 3 inputs: the answers
    data = {}
    for name, spec in launches.items():
        try:
            data[name] = read_launch(pass_dir, name, spec["seeds"], ok_finish)
        except (ReadError, OSError, ValueError) as e:
            out["reading_errors"].append(str(e))
            data[name] = None
    answers_ok, errors, counts = True, {}, {}
    for name, spec in launches.items():
        got = data[name]
        n_expected = expected_n(spec["questions"])
        if got is None or got["missing_seeds"] or got["async_left"]:
            answers_ok = False
            counts[name] = None if got is None else {"missing_seeds": got["missing_seeds"],
                                                     "async_left": got["async_left"]}
            continue
        per_seed = {seed: len(rows) for seed, rows in got["answers"].items()}
        counts[name] = per_seed
        if any(v != n_expected for v in per_seed.values()):
            answers_ok = False
        keys = [[a["q"] for a in rows] for rows in got["answers"].values()]
        if any(k != keys[0] for k in keys[1:]):
            answers_ok = False
            out["reading_errors"].append("%s: the repeats do not list the same questions in the same order" % name)
        errors[name] = {
            "answers_in_error": sum(a["error"] for rows in got["answers"].values() for a in rows),
            "cut_at_limit": sum(a["finish"] == "length" for rows in got["answers"].values() for a in rows),
            "log_error_lines": count_log_lines(os.path.join(pass_dir, "launches", name, "tool.log"),
                                               r["error_log_patterns"]),
            "log_retry_lines": count_log_lines(os.path.join(pass_dir, "launches", name, "tool.log"),
                                               r["retry_log_patterns"]),
            "grader_exceptions": count_log_lines(os.path.join(pass_dir, "launches", name, "tool.log"),
                                                 r["grader_exception_patterns"]),
            "rc": (record.get("launches") or {}).get(name, {}).get("rc")}
    no_error = all(e["answers_in_error"] == 0 and e["log_error_lines"] == 0 and e["rc"] == 0
                   for e in errors.values()) and len(errors) == len(launches)
    out["checks"]["answers_complete"] = {"ok": answers_ok, "per_seed": counts}
    out["checks"]["no_error"] = {"ok": no_error, "per_launch": errors}

    # scores computed again, and the tool's
    scores, agree = {}, True

    def mean_right(rows):
        return 100.0 * sum(a["right"] for a in rows) / len(rows) if rows else None

    if data.get("mmlu_pro") and 0 in data["mmlu_pro"]["answers"]:
        rows0 = data["mmlu_pro"]["answers"][0]
        scores["mmlu_pro"] = {"ours": mean_right(rows0)}
    for name in ("gpqa",):
        if data.get(name) and len(data[name]["answers"]) == len(launches[name]["seeds"]):
            per_q = list(zip(*[data[name]["answers"][sd] for sd in launches[name]["seeds"]]))
            ks = [sum(a["right"] for a in q) for q in per_q]
            reps = len(launches[name]["seeds"])
            scores[name] = {"ours": 100.0 * sum(k / reps for k in ks) / len(ks) if ks else None,
                            "e": e_repeats(ks, reps), "questions": len(ks)}
    if data.get("ifbench") and len(data["ifbench"]["answers"]) == len(launches["ifbench"]["seeds"]):
        per_q = list(zip(*[data["ifbench"]["answers"][sd] for sd in launches["ifbench"]["seeds"]]))
        reps = len(launches["ifbench"]["seeds"])
        for note in ("strict", "loose"):
            ks = [sum(a[note] for a in q) for q in per_q]
            scores["ifbench_" + note] = {"ours": 100.0 * sum(k / reps for k in ks) / len(ks) if ks else None,
                                         "e": e_repeats(ks, reps), "questions": len(ks)}
    keyed = {"mmlu_pro": ("mmlu_pro", r["tool_keys"]["mmlu_pro"]),
             "gpqa": ("gpqa", r["tool_keys"]["gpqa"]),
             "ifbench_strict": ("ifbench", r["tool_keys"]["ifbench_strict"]),
             "ifbench_loose": ("ifbench", r["tool_keys"]["ifbench_loose"])}
    for key, (launch, (bench, mode, metric)) in keyed.items():
        tool = tool_scores(pass_dir, launch, bench, mode, [metric])
        sc = scores.setdefault(key, {"ours": None})
        sc["tool_metrics_json"] = (tool["metrics_json"] or {}).get(metric)
        sc["tool_results_yml"] = (tool["results_yml"] or {}).get(metric)
        sc["results_yml_exists"] = tool["results_yml_exists"]
        if key == "gpqa":  # published for GPQA only
            sc["tool_std_err_across_runs"] = tool["std_err_across_runs"]
        ok = _agree(sc["ours"], sc["tool_metrics_json"], tol) and tool["results_yml_exists"]
        if tool["results_yml_checked"]:
            ok = ok and _agree(sc["ours"], sc["tool_results_yml"], tol)
        sc["agrees_with_tool"] = ok
        agree = agree and ok
    out["checks"]["tool_scores_found_again"] = {"ok": agree, "tolerance_points": tol}

    # MMLU-Pro's second sample (check 5) and its standard error
    seed1 = record.get("seed1") or {}
    n_main_full = launches["mmlu_pro"]["questions"]
    n_second_full = launches["mmlu_pro_seed1"]["questions"]
    second_ok = False
    if data.get("mmlu_pro_seed1") and 1 in data["mmlu_pro_seed1"]["answers"] and "mmlu_pro" in scores \
            and data.get("mmlu_pro") and 0 in data["mmlu_pro"]["answers"]:
        rows1 = data["mmlu_pro_seed1"]["answers"][1]
        rows0 = data["mmlu_pro"]["answers"][0]
        second_ok = len(rows1) == expected_n(n_second_full)
        if seed1.get("draw_seed") not in (None, s["seed1"]["draw_seed"]):
            out["reading_errors"].append("mmlu_pro_seed1: drawn with another seed than the settings'")
        indices = draw_second_sample(n_main_full, n_second_full, s["seed1"]["draw_seed"])
        overlap = [(j, idx) for j, idx in enumerate(indices[:len(rows1)]) if idx < len(rows0)]
        aligned = all(rows1[j]["q"] == rows0[idx]["q"] for j, idx in overlap)
        if not aligned:
            second_ok = False
            out["reading_errors"].append("mmlu_pro_seed1: its questions are not the drawn ones")
        disagreements = sum(rows1[j]["right"] != rows0[idx]["right"] for j, idx in overlap)
        scores["mmlu_pro"]["second_sample"] = {"answers": len(rows1), "common_questions": len(overlap),
                                               "disagreements": disagreements, "aligned": aligned}
        scores["mmlu_pro"]["e"] = (e_second_sample(disagreements, len(overlap), len(rows0)) if overlap else None)
    # the container compared the second sample's answered questions with its input file (hashes): a trial pass has
    # few common questions with seed 0, so this is its only proof that the drawn file was used
    if seed1.get("input_used") is False:
        second_ok = False
        out["reading_errors"].append("mmlu_pro_seed1: the questions answered are not those of its input file")
    out["checks"]["second_sample_exists"] = {"ok": second_ok, "input_used": seed1.get("input_used")}
    out["checks"]["server"] = check_server(pass_dir, record, s)
    out["checks"]["datasets"] = check_datasets(record, s, trial)
    out["scores"] = scores
    names = ("server", "datasets", "answers_complete", "no_error", "tool_scores_found_again", "second_sample_exists")
    # a fake server (stage 0) leaves check 1 not applicable: allowed in a trial pass only
    passed = {n: out["checks"][n]["ok"] is True or (n == "server" and trial and out["checks"][n]["ok"] is None)
              for n in names}
    out["failed_checks"] = [n for n in names if not passed[n]]
    out["valid"] = not out["failed_checks"] and not out["reading_errors"]

    # verdicts, and IFBench without verdict
    nv = r["nvidia"]
    for name in r["judged"]:
        sc = scores.get(name) or {}
        if sc.get("ours") is None or sc.get("e") is None:
            out["tests"][name] = {"verdict": None, "why": "score or standard error not computable"}
            continue
        out["tests"][name] = judge(sc["ours"], nv[name], sc["e"], k_se, r["net_loss_factor"])
        out["tests"][name]["verdict"] = "reproduced" if out["tests"][name]["reproduced"] else "not reproduced"
    ifb = {"verdict": None, "nvidia": nv["ifbench"]}
    for note in ("strict", "loose"):
        sc = scores.get("ifbench_" + note) or {}
        ifb[note] = sc.get("ours")
        ifb["e_" + note] = sc.get("e")
        # the judged tests' width and comparison, judge()'s own: no verdict comes out of it
        ifb["near_" + note] = (sc.get("ours") is not None and sc.get("e") is not None
                               and near_nvidia(sc["ours"], nv["ifbench"], sc["e"], k_se))
        ifb["width_" + note] = k_se * SQRT2 * sc["e"] if sc.get("e") is not None else None
    both = all((out["tests"].get(n) or {}).get("reproduced") for n in r["judged"])
    one_near = ifb["near_strict"] != ifb["near_loose"]
    ifb["observation"] = None
    ifb["observation_withheld"] = None
    if both and one_near:  # an observation, never a verdict; its sentence gives both readings
        near = "strict" if ifb["near_strict"] else "loose"
        if observation_side_ok(near, ifb["strict"], ifb["loose"], ifb["width_strict"], ifb["width_loose"],
                               nv["ifbench"]):
            ifb["observation"] = {"near": near, "far": "loose" if near == "strict" else "strict",
                                  "width": ifb["width_" + near],
                                  "gap": observation_gap(near, ifb["strict"], ifb["loose"], nv["ifbench"])}
        else:  # the other score on the wrong side of NVIDIA's figure: IFBench's line alone
            ifb["observation_withheld"] = "%s score near NVIDIA's, the other not on the side its sentence names" % near
    ifb["guard"] = None
    if ifb.get("e_strict") is not None and ifb.get("e_loose") is not None:  # the guard, whatever the judged tests say
        ifb["guard"] = ifbench_guard(ifb["strict"], ifb["loose"], ifb["e_strict"], ifb["e_loose"], nv["ifbench"],
                                     k_se, r["ifbench_guard_stop_factor"])
    out["ifbench"] = ifb
    judged = [out["tests"][n] for n in r["judged"]]
    guard = ifb["guard"] or {}
    stops = [n for n in r["judged"] if (out["tests"][n] or {}).get("net_loss")]
    if guard.get("loose_far_below"):
        stops.append("ifbench (its loose score below NVIDIA's by more than twice its width)")
    out["actions"] = []
    if guard.get("both_below"):
        out["actions"].append("IFBench's guard: both scores below NVIDIA's by more than their widths: read the "
                              "logs, a new run only if a setting differing from the plan is found")
    for n in r["judged"]:
        if (out["tests"][n] or {}).get("verdict") == "not reproduced":
            out["actions"].append("%s not reproduced: read the logs" % n)
    if not out["valid"]:
        out["next_step"] = "failure of the installation: nothing of this pass is published; correct, then run again"
        out["actions"] = []
    elif any(t.get("verdict") is None for t in judged):
        out["next_step"] = "no verdict: a score or a standard error is missing"
    elif stops:
        out["next_step"] = "stop before step 2: " + "; ".join(
            ("net loss on %s" % x) if x in r["judged"] else x for x in stops)
    elif all(t["reproduced"] for t in judged):
        out["next_step"] = "both judged tests reproduced: steps 2 to 4 serve this installation"
    else:
        out["next_step"] = "a judged test not reproduced, without a net loss: steps 2 to 4 go on, the gap is written in the limits"
    out["reproduced_count"] = sum(1 for t in judged if t.get("reproduced"))
    out["mean_requests_running"] = record.get("mean_requests_running")
    # the requests sent again, counted on the server's side by the container; internal, never in a sentence
    out["requests_sent_again"] = record.get("server_requests")
    out["phrases"] = phrases(out, s) if out["valid"] else None
    if trial:
        out["note"] = "trial pass: the verdict has no value (a few questions); only the checks count"
    return out


def _f2(x):
    return "%.2f" % x


def _signed(x):
    """Two decimals with their sign; a difference that rounds to zero is written +0.00, never -0.00."""
    y = round(x, 2) + 0.0  # round(-0.003, 2) is -0.0, and -0.0 + 0.0 is 0.0
    return ("+%.2f" if y >= 0 else "-%.2f") % abs(y)


def phrases(out, s):
    """The sentences, filled; their text comes from the settings, where it is frozen before the measure,
    with the texts changed after it (reviewed())."""
    p = reviewed(s["phrases"])
    lines = {"status": p["status"], "main": p["main"].format(k=out["reproduced_count"])}
    for name in s["rule"]["judged"]:
        t = out["tests"][name]
        if t.get("verdict") is None:
            continue
        e_text = p["e_text"].format(e=_f2(t["e"]))
        if name == "mmlu_pro":
            e_text += p["mmlu_pro_e_note"]
        e_tool = (out["scores"].get(name) or {}).get("tool_std_err_across_runs")
        if name == "gpqa" and e_tool is not None:  # the tool's own estimate, beside ours
            e_text += p["gpqa_e_note"].format(e_tool=_f2(e_tool))
        lines[name] = p["judged_line"].format(benchmark=p["names"][name], nvidia=_f2(t["nvidia"]),
                                              ours=_f2(t["ours"]), e_text=e_text, d=_signed(t["d"]),
                                              allowed=_f2(t["allowed"]), result=t["verdict"])
        if not t["reproduced"]:
            lines[name + "_after_search"] = p["not_reproduced_choices"]
    ifb = out["ifbench"]
    if ifb.get("strict") is not None and ifb.get("loose") is not None:
        lines["ifbench"] = p["ifbench_line"].format(strict=_f2(ifb["strict"]), e_strict=_f2(ifb["e_strict"]),
                                                    loose=_f2(ifb["loose"]), e_loose=_f2(ifb["e_loose"]))
    if ifb.get("observation"):  # the sentence of the score that lies near, with both readings
        o = ifb["observation"]
        lines["ifbench_observation"] = p["ifbench_observation_" + o["near"]].format(
            width=_f2(o["width"]), gap=_f2(o["gap"]))
    g = ifb.get("guard") or {}
    if g.get("both_below"):  # the guard's sentence, then, after the log search, IFBench's own:
        # IFBench never gets "reproduced" nor "not reproduced"
        lines["ifbench_guard"] = p["ifbench_guard"].format(d_strict=_f2(g["strict_below_by"]),
                                                           d_loose=_f2(g["loose_below_by"]))
        lines["ifbench_after_search"] = p["ifbench_after_search"]
    n = out.get("mean_requests_running")
    lines["scope"] = p["scope"].format(n="%d" % round(n) if n is not None else "{n}")
    lines["livecodebench"] = p["livecodebench"]
    return lines


def _strings(x, path=()):
    """Every string value of a JSON object, with its path (keys; "[]" for an item of a list)."""
    if isinstance(x, str):
        yield path, x
    elif isinstance(x, dict):
        for k, v in x.items():
            yield from _strings(v, path + (k,))
    elif isinstance(x, list):
        for v in x:
            yield from _strings(v, path + ("[]",))


def publishable(out):
    """The verdict for publication, a new object: without the fields of INTERNAL; refused (ValueError)
    unless it is the measure's valid verdict without a failed check, with the texts changed after it (AMENDED_TEXTS), and
    unless every string it keeps sits in one of TEXT_FIELDS, so that no text of a benchmark's question can pass."""
    if out.get("pass") != "measure" or out.get("trial") or out.get("valid") is not True or out.get("failed_checks"):
        raise ValueError("only the measure's valid verdict, without a failed check, is published")
    phrases = out.get("phrases") or {}
    if not all(new in phrases.get(key, "") and old not in phrases.get(key, "") for key, old, new in AMENDED_TEXTS):
        raise ValueError("its sentences are not the ones changed after the measure (verdict_amended.json, written by "
                         "verdicts.py)")
    pub = json.loads(json.dumps(out))
    for path in INTERNAL:
        *parents, last = path.split(".")
        node = pub
        for key in parents:
            node = node.get(key) if isinstance(node, dict) else None
        if isinstance(node, dict):
            node.pop(last, None)
    fields = [tuple(t.split(".")) for t in TEXT_FIELDS]
    stray = sorted({".".join(p) for p, _ in _strings(pub)
                    if not any(len(f) == len(p) and all(a in ("*", b) for a, b in zip(f, p)) for f in fields)})
    if stray:
        raise ValueError("strings outside the known fields, which could hold a question: %s" % ", ".join(stray))
    return pub


def _printable(out):
    """What main() prints: the verdict without the sentences' long texts."""
    keep = {k: out[k] for k in ("pass", "trial", "valid", "failed_checks", "reading_errors", "next_step",
                                "reproduced_count", "actions", "requests_sent_again")}
    keep["tests"] = {n: {k: (round(v, 4) if isinstance(v, float) else v) for k, v in t.items()}
                     for n, t in out["tests"].items()}
    keep["ifbench"] = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in out["ifbench"].items()}
    return keep


def main(argv):
    import argparse
    ap = argparse.ArgumentParser(prog="verdicts.py")
    ap.add_argument("pass_dir")
    ap.add_argument("--settings", default=None, help="default: settings.json next to the pass folder")
    ap.add_argument("--out", default=None, help="write the whole result here (JSON)")
    a = ap.parse_args(argv)
    s = None
    if a.settings:
        with open(a.settings) as f:
            s = json.load(f)
    out = rule(a.pass_dir, s)
    if a.out:
        with open(a.out, "w") as f:
            json.dump(out, f, indent=1, sort_keys=True)
    print(json.dumps(_printable(out), indent=1, sort_keys=True))
    return 0 if out["valid"] else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
