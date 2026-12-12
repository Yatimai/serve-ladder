"""Tests of verdicts.py on invented passes, without Modal.
Each case writes a pass folder laid out as modal_nemo_eval.py writes one (pass.json, launches/<name>/tool.log and
out/eval-results/<benchmark>/output*.jsonl and metrics.json, out/results.yml, the server's log and the triton files),
with the fields NeMo Skills writes (problem, expected_answer, symbolic_correct, finish_reason, num_generated_tokens;
for IFBench strict_eval and loose_eval), on a small test (the settings' question counts made small), and checks the
rule's answer: reproduced, not reproduced above or below NVIDIA, the net loss, the frontiers of both comparisons, every
failure of a pass's checks, IFBench without a verdict and its observation, the standard errors on hand-computed
cases, the sentences, and the rule computed again from the files by the command line. Also: every sentence filled
again here from its template, the side of the other score for IFBench's observation, the requests sent again kept
and never written in a sentence, the sentence after IFBench's log search.
The texts changed after the measure: the gap of IFBench's observation (NVIDIA's figure against our other score),
the four texts that change, a template with neither the earlier words nor the changed ones refused; planted defects
(each must make its own check fail): the earlier gap, the texts not applied, a template with neither kept.
The publishable verdict (verdicts.publishable, written by public_verdict.py): the measure's valid verdict with the
texts changed after it, without the internal fields (requests_sent_again, phrases.status), everything else the
same, no question; refused: a trial pass, an invalid pass, the earlier texts, a string outside the known fields
(a question put in another field); public_verdict.py writes it as verdicts.py writes a verdict and never over a file;
planted defects: the internal fields kept, any string accepted (the strings not looked at), the earlier texts
accepted.
Usage: PYTHONDONTWRITEBYTECODE=1 python3 -I -B test_verdicts.py <empty work folder>   (exit 0 if every case holds)
"""
import copy
import json
import math
import os
import random
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import verdicts as v  # noqa: E402

import yaml  # noqa: E402

N = {"mmlu_pro": 120, "mmlu_pro_seed1": 40, "gpqa": 30, "ifbench": 200}
SEEDS = {"mmlu_pro": [0], "mmlu_pro_seed1": [1], "gpqa": list(range(8)), "ifbench": list(range(8))}


def settings():
    with open(os.path.join(HERE, "nemo_eval_settings.json")) as f:
        s = json.load(f)
    for name, n in N.items():
        s["tool"]["launches"][name]["questions"] = n
    s["datasets"]["mmlu_pro"]["md5"] = {"datasets/TIGER-Lab___mmlu-pro/x.arrow": "0" * 32}
    for rel in s["datasets"]["prepared"]:
        s["datasets"]["prepared"][rel]["md5"] = "1" * 32
    s["datasets"]["prepared"]["mmlu-pro/test.jsonl"]["lines"] = N["mmlu_pro"]
    s["datasets"]["prepared"]["gpqa/diamond.jsonl"]["lines"] = N["gpqa"]
    s["datasets"]["prepared"]["ifbench/test.jsonl"]["lines"] = N["ifbench"]
    return s


def write_jsonl(path, rows, last_newline=True):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    text = "".join(json.dumps(r) + "\n" for r in rows)
    with open(path, "w") as f:
        f.write(text if last_newline else text[:-1])


def mcq_row(q, right, finish="stop", tokens=1000):
    return {"problem": "invented question %d" % q, "expected_answer": "A", "predicted_answer": "A" if right else "B",
            "generation": "Answer: A" if right else "Answer: B", "symbolic_correct": right,
            "num_generated_tokens": tokens, "finish_reason": finish, "subset_for_metrics": "s%d" % (q % 3)}


def if_row(q, strict, loose, finish="stop"):
    return {"key": q, "prompt": "invented prompt %d" % q, "instruction_id_list": ["x"], "kwargs": [{}],
            "response": "invented answer", "num_generated_tokens": 500, "finish_reason": finish,
            "strict_eval": {"follow_all_instructions": strict, "follow_instruction_list": [strict]},
            "loose_eval": {"follow_all_instructions": loose, "follow_instruction_list": [loose]}}


def tool_metrics(bench, mode, values, stats=None):
    """metrics.json as NeMo Skills writes it (summarize_results: {benchmark: {mode: {metric: value}}})."""
    d = {bench: {mode: dict(values, num_entries=1)}}
    if stats:
        d[bench][mode].update(stats)
    return d


def results_yml(bench, mode, values):
    return {"results": {"tasks": {bench: {"metrics": {mode: {"scores": {k: {"value": x, "stats": {}}
                                                                         for k, x in values.items()}}}}}}}


class Pass:
    """An invented pass: answers drawn from per-question probabilities with a fixed seed."""

    def __init__(self, root, s, seed=7, p_shift=0.0):
        self.root, self.s = root, s
        rng = random.Random(seed)
        self.p = {name: [min(1.0, max(0.0, rng.random() + p_shift)) for _ in range(N[name if name != "mmlu_pro_seed1"
                                                                                   else "mmlu_pro"])]
                  for name in ("mmlu_pro", "gpqa", "ifbench")}
        self.answers = {}
        main = [rng.random() < p for p in self.p["mmlu_pro"]]
        self.answers["mmlu_pro"] = {0: main}
        idx = v.draw_second_sample(N["mmlu_pro"], N["mmlu_pro_seed1"], s["seed1"]["draw_seed"])
        self.idx = idx
        self.answers["mmlu_pro_seed1"] = {1: [rng.random() < self.p["mmlu_pro"][i] for i in idx]}
        self.answers["gpqa"] = {sd: [rng.random() < p for p in self.p["gpqa"]] for sd in range(8)}
        self.answers["ifbench"] = {sd: [(rng.random() < p, rng.random() < min(1.0, p + 0.2))
                                        for p in self.p["ifbench"]] for sd in range(8)}
        self.finish = {}  # (launch, seed, q) -> finish reason override
        self.metric_shift = {}  # key -> added to the tool's score
        self.rc = {n: 0 for n in N}
        self.log_lines = {n: [] for n in N}
        self.record_changes = {}
        self.server_args = copy.deepcopy(s["server"]["expected_non_default_args"])
        self.cvt_rs = True
        self.drop_line = None  # (launch, seed)
        self.leftover_async = None
        self.no_last_newline = None
        self.swap = None
        self.no_results_yml = None

    def ours(self):
        m = self.answers["mmlu_pro"][0]
        sc = {"mmlu_pro": 100.0 * sum(m) / len(m)}
        g = self.answers["gpqa"]
        sc["gpqa"] = 100.0 * sum(sum(g[sd]) for sd in range(8)) / (8 * len(g[0]))
        i = self.answers["ifbench"]
        sc["ifbench_strict"] = 100.0 * sum(a[0] for sd in range(8) for a in i[sd]) / (8 * len(i[0]))
        sc["ifbench_loose"] = 100.0 * sum(a[1] for sd in range(8) for a in i[sd]) / (8 * len(i[0]))
        return sc

    def write(self, name="pass_a"):
        d = os.path.join(self.root, name)
        if os.path.exists(d):
            shutil.rmtree(d)
        sc = self.ours()
        for launch in N:
            bench = v.BENCH_OF[launch]
            out = os.path.join(d, "launches", launch, "out", "eval-results", bench)
            os.makedirs(out, exist_ok=True)
            for sd, ans in self.answers[launch].items():
                rows = []
                for q, a in enumerate(ans):
                    qid = self.idx[q] if launch == "mmlu_pro_seed1" else q
                    fin = self.finish.get((launch, sd, q), "stop")
                    rows.append(if_row(qid, a[0], a[1], fin) if launch == "ifbench" else mcq_row(qid, a, fin))
                if self.swap == (launch, sd):
                    rows[0], rows[1] = rows[1], rows[0]
                if self.drop_line == (launch, sd):
                    rows = rows[:-1]
                fname = "output.jsonl" if len(SEEDS[launch]) == 1 else "output-rs%d.jsonl" % sd
                write_jsonl(os.path.join(out, fname), rows, last_newline=self.no_last_newline != (launch, sd))
            if self.leftover_async == launch:
                write_jsonl(os.path.join(out, "output-rs3.jsonl-async"), [{"x": 1}])
            mode = "pass@1" if len(SEEDS[launch]) == 1 else "pass@1[avg-of-8]"
            if launch == "ifbench":
                vals = {"prompt_strict_accuracy": sc["ifbench_strict"] + self.metric_shift.get("ifbench_strict", 0),
                        "prompt_loose_accuracy": sc["ifbench_loose"] + self.metric_shift.get("ifbench_loose", 0)}
                stats = {"prompt_statistics": {"avg": 0.5, "std_dev_across_runs": 0.02, "avg_sample_std_dev": 0.4,
                                               "std_err_across_runs": 0.007}}
            elif launch == "gpqa":
                vals = {"symbolic_correct": sc["gpqa"] + self.metric_shift.get("gpqa", 0)}
                stats = {"symbolic_correct_statistics": {"avg": sc["gpqa"] / 100, "std_dev_across_runs": 0.03,
                                                         "avg_sample_std_dev": 0.4, "std_err_across_runs": 0.0106}}
            elif launch == "mmlu_pro":
                vals = {"symbolic_correct": sc["mmlu_pro"] + self.metric_shift.get("mmlu_pro", 0)}
                stats = None
            else:
                vals = {"symbolic_correct": 100.0 * sum(self.answers[launch][1]) / len(self.answers[launch][1])}
                stats = None
            with open(os.path.join(out, "metrics.json"), "w") as f:
                json.dump(tool_metrics(bench, mode, vals, stats), f)
            if self.no_results_yml != launch:
                with open(os.path.join(d, "launches", launch, "out", "results.yml"), "w") as f:
                    yaml.safe_dump(results_yml(bench, mode, vals), f)
            with open(os.path.join(d, "launches", launch, "tool.log"), "w") as f:
                f.write("".join(line + "\n" for line in ["[I] invented log"] + self.log_lines[launch]))
        with open(os.path.join(self.root, "server.log"), "w") as f:
            f.write("(APIServer pid=1) INFO 11-28 10:00:00 [startup.py:96] non-default args: %r\n" % self.server_args)
        kdir = os.path.join(self.root, "triton_cvt_rs")
        if os.path.exists(kdir):
            shutil.rmtree(kdir)
        os.makedirs(kdir)
        with open(os.path.join(kdir, "00_kernel.ptx"), "w") as f:
            f.write("ld.global\n%s\n" % ("cvt.rs.f16x2.f32 %r1, %f1, %f2, %r2;" if self.cvt_rs else "cvt.rn.f16.f32"))
        ds = self.s["datasets"]
        record = {"kind": "measure", "trial": False, "limit_samples": None,
                  "server": {"kind": "vllm", "log": "../server.log", "cvt_rs_dir": "../triton_cvt_rs"},
                  "datasets": {"gpqa": {"md5": ds["gpqa"]["md5"], "revisions": [ds["gpqa"]["revision"]]},
                               "mmlu_pro": {"md5": ds["mmlu_pro"]["md5"], "revisions": [ds["mmlu_pro"]["revision"]]},
                               "ifbench": {"md5": ds["ifbench"]["md5"]},
                               "prepared": {k: dict(x) for k, x in ds["prepared"].items()},
                               "prepared_again_same": True},
                  "launches": {n: {"rc": self.rc[n]} for n in N},
                  "seed1": {"draw_seed": self.s["seed1"]["draw_seed"], "input_used": True},
                  "mean_requests_running": 412.4}
        for k, x in self.record_changes.items():
            cur = record
            keys = k.split(".")
            for kk in keys[:-1]:
                cur = cur[kk]
            cur[keys[-1]] = x
        with open(os.path.join(d, "pass.json"), "w") as f:
            json.dump(record, f)
        return d


def run_rule(p, s, name="pass_a"):
    return v.rule(p.write(name), s)


def with_nvidia(s, sc, offsets):
    """Settings whose NVIDIA scores sit at ours minus the given offsets (points)."""
    s2 = copy.deepcopy(s)
    for k, off in offsets.items():
        s2["rule"]["nvidia"][k] = sc[k] - off
    return s2


def main():
    work = sys.argv[1]
    if os.listdir(work):
        sys.exit("the work folder must be empty")
    s = settings()
    checks = []

    def check(name, ok, *details):
        checks.append((name, bool(ok), details))

    # standard errors, by hand
    check("e of 8 repeats: k = 8 or 0 gives 0", v.e_repeats([8, 0, 8], 8) == 0.0)
    e = v.e_repeats([4, 2, 8], 8)
    check("e of 8 repeats: (100/3) * sqrt((16 + 12 + 0) / 448)", abs(e - 100 / 3 * math.sqrt(28 / 448)) < 1e-12, e)
    e2 = v.e_second_sample(160, 2000, 12032)
    check("e of MMLU-Pro: 160 disagreements give 100 * sqrt(160 / (4000 * 12032)) = 0.182",
          abs(e2 - 100 * math.sqrt(160 / (4000 * 12032))) < 1e-12 and abs(e2 - 0.1823) < 1e-3, e2)
    # the comparisons' frontiers
    j = v.judge(2 * math.sqrt(2) * 0.5, 0.0, 0.5)  # d and the allowed gap are then the same float
    check("|d| equal to the allowed gap is not reproduced (strict <)", not j["reproduced"] and j["d"] == j["allowed"],
          j["d"], j["allowed"])
    j = v.judge(80.0 + 2 * math.sqrt(2) * 0.5 - 1e-9, 80.0, 0.5)
    check("|d| just under the allowed gap is reproduced", j["reproduced"])
    j = v.judge(80.0 - 2 * math.sqrt(2) * 0.5 - 1e-9, 80.0, 0.5)
    check("just under NVIDIA's minus the allowed gap: not reproduced, not a net loss",
          not j["reproduced"] and not j["net_loss"])
    allowed = 2 * math.sqrt(2) * 0.5
    j = v.judge(-2 * allowed, 0.0, 0.5)  # -d and twice the allowed gap are then the same float
    check("exactly twice the allowed gap below: not a net loss (more than twice is)",
          not j["net_loss"] and -j["d"] == 2 * j["allowed"], j["d"], j["allowed"])
    j = v.judge(80.0 - 4 * math.sqrt(2) * 0.5 - 1e-6, 80.0, 0.5)
    check("more than twice the allowed gap below: a net loss", j["net_loss"] and not j["reproduced"])
    j = v.judge(80.0 + 10, 80.0, 0.5)
    check("far above NVIDIA: not reproduced, never a net loss", not j["reproduced"] and not j["net_loss"])
    check("near NVIDIA's IFBench figure: judge's comparison, so exactly at the width is not near (strict <)",
          not v.near_nvidia(2 * math.sqrt(2) * 0.5, 0.0, 0.5) and v.near_nvidia(2 * math.sqrt(2) * 0.5 - 1e-9, 0.0, 0.5))
    check("signed differences: two decimals, +0.00 for a difference that rounds to zero, never -0.00",
          [v._signed(x) for x in (-0.003, -0.0008, 0.004, -0.005, -1.234, 2.5)]
          == ["+0.00", "+0.00", "+0.00", "-0.01", "-1.23", "+2.50"])
    check("the second sample's draw is fixed by its seed", v.draw_second_sample(12032, 2000, 20261127)
          == v.draw_second_sample(12032, 2000, 20261127) and len(set(v.draw_second_sample(12032, 2000, 20261127)))
          == 2000)

    # a valid pass, both judged tests reproduced
    root = os.path.join(work, "run")
    os.makedirs(root)
    base = Pass(root, s)
    sc = base.ours()
    r0 = run_rule(base, s)
    e_m, e_g = r0["scores"]["mmlu_pro"]["e"], r0["scores"]["gpqa"]["e"]
    s_ok = with_nvidia(s, sc, {"mmlu_pro": 0.5 * 2 * math.sqrt(2) * e_m, "gpqa": -0.5 * 2 * math.sqrt(2) * e_g})
    r = run_rule(base, s_ok)
    check("valid pass: every check holds", r["valid"] and not r["failed_checks"], r["failed_checks"],
          r["reading_errors"])
    check("valid pass: both judged tests reproduced, next step stated",
          r["tests"]["mmlu_pro"]["reproduced"] and r["tests"]["gpqa"]["reproduced"] and r["reproduced_count"] == 2
          and r["next_step"].startswith("both judged tests reproduced"))
    check("our scores equal the invented ones", abs(r["scores"]["gpqa"]["ours"] - sc["gpqa"]) < 1e-9
          and abs(r["scores"]["mmlu_pro"]["ours"] - sc["mmlu_pro"]) < 1e-9)
    ks = [sum(base.answers["gpqa"][sd][q] for sd in range(8)) for q in range(N["gpqa"])]
    check("GPQA's e computed question by question", abs(e_g - v.e_repeats(ks, 8)) < 1e-12)
    e_if = {}
    for i, note in enumerate(("strict", "loose")):
        ks_i = [sum(base.answers["ifbench"][sd][q][i] for sd in range(8)) for q in range(N["ifbench"])]
        e_if[note] = v.e_repeats(ks_i, 8)
        check("IFBench's %s e computed question by question, with its own meaning of right" % note,
              abs(r0["scores"]["ifbench_" + note]["e"] - e_if[note]) < 1e-12)
    d_dis = sum(base.answers["mmlu_pro_seed1"][1][jj] != base.answers["mmlu_pro"][0][i]
                for jj, i in enumerate(base.idx))
    check("MMLU-Pro's e from the disagreements of the second sample",
          r["scores"]["mmlu_pro"]["second_sample"]["disagreements"] == d_dis
          and abs(e_m - v.e_second_sample(d_dis, N["mmlu_pro_seed1"], N["mmlu_pro"])) < 1e-12, d_dis)
    check("IFBench gets no verdict, its two scores and standard errors are given",
          r["ifbench"]["verdict"] is None and abs(r["ifbench"]["strict"] - sc["ifbench_strict"]) < 1e-9
          and abs(r["ifbench"]["loose"] - sc["ifbench_loose"]) < 1e-9 and r["ifbench"]["e_strict"] > 0
          and "ifbench" not in r["tests"])
    check("the tool's own standard error: GPQA's kept beside ours (points), none for IFBench",
          abs(r["scores"]["gpqa"]["tool_std_err_across_runs"] - 1.06) < 1e-9
          and "tool_std_err_across_runs" not in r["scores"]["ifbench_strict"]
          and "tool_std_err_across_runs" not in r["scores"]["ifbench_loose"])
    ph = r["phrases"]
    check("sentences: two decimals, signed difference, no en or em dash",
          ph and "ours %.2f" % sc["mmlu_pro"] in ph["mmlu_pro"] and ("difference +" in ph["mmlu_pro"])
          and "estimated from a second sample on 2,000 random questions" in ph["mmlu_pro"]
          and "difference -" in ph["gpqa"] and "about 412 requests" in ph["scope"]
          and all(chr(0x2013) not in t and chr(0x2014) not in t for t in ph.values() if isinstance(t, str)),
          ph.get("gpqa"))
    check("GPQA's line gives the tool's own estimate beside ours",
          "(standard error %.2f; the evaluation tool's own estimate, from the spread of its 8 runs: 1.06)"
          % e_g in ph["gpqa"], ph["gpqa"])
    P = v.reviewed(s["phrases"])  # the settings' templates with the texts changed after the measure

    def judged_text(name, nvidia, ours, e, result, e_tool=None):
        """A judged test's line, filled here from the settings' template with this test's numbers."""
        e_text = P["e_text"].format(e="%.2f" % e) + (P["mmlu_pro_e_note"] if name == "mmlu_pro" else "")
        if e_tool is not None:
            e_text += P["gpqa_e_note"].format(e_tool="%.2f" % e_tool)
        dd = round(ours - nvidia, 2) + 0.0
        return P["judged_line"].format(benchmark=P["names"][name], nvidia="%.2f" % nvidia, ours="%.2f" % ours,
                                       e_text=e_text, d=("+%.2f" if dd >= 0 else "-%.2f") % abs(dd),
                                       allowed="%.2f" % (2 * math.sqrt(2) * e), result=result)

    e_g_ind = v.e_repeats(ks, 8)
    e_m_ind = v.e_second_sample(d_dis, N["mmlu_pro_seed1"], N["mmlu_pro"])
    nv_ok = s_ok["rule"]["nvidia"]
    check("sentences filled again here: the main one (2 of 2), both judged lines, IFBench's line, its guard, the "
          "scope, LiveCodeBench",
          ph["main"] == P["main"].format(k=2)
          and ph["mmlu_pro"] == judged_text("mmlu_pro", nv_ok["mmlu_pro"], sc["mmlu_pro"], e_m_ind, "reproduced")
          and ph["gpqa"] == judged_text("gpqa", nv_ok["gpqa"], sc["gpqa"], e_g_ind, "reproduced", e_tool=1.06)
          and ph["ifbench"] == P["ifbench_line"].format(
              strict="%.2f" % sc["ifbench_strict"], e_strict="%.2f" % e_if["strict"],
              loose="%.2f" % sc["ifbench_loose"], e_loose="%.2f" % e_if["loose"])
          and ph["ifbench_guard"] == P["ifbench_guard"].format(
              d_strict="%.2f" % (nv_ok["ifbench"] - sc["ifbench_strict"]),
              d_loose="%.2f" % (nv_ok["ifbench"] - sc["ifbench_loose"]))
          and ph["scope"] == P["scope"].format(n="412")
          and ph["livecodebench"] == P["livecodebench"] and ph["status"] == P["status"]
          and "mmlu_pro_after_search" not in ph and "gpqa_after_search" not in ph, ph)
    # not reproduced: above, below without a net loss, below with a net loss
    s_up = with_nvidia(s, sc, {"mmlu_pro": 0.0, "gpqa": 1.2 * 2 * math.sqrt(2) * e_g})
    r = run_rule(base, s_up)
    check("GPQA above NVIDIA beyond the allowed gap: not reproduced, steps 2 to 4 go on",
          not r["tests"]["gpqa"]["reproduced"] and not r["tests"]["gpqa"]["net_loss"]
          and r["next_step"].startswith("a judged test not reproduced, without a net loss")
          and any(a.startswith("gpqa not reproduced: read the logs") for a in r["actions"]))
    check("sentences filled again here when GPQA is not reproduced: 1 of 2, GPQA's line, the two after-search choices",
          r["phrases"]["main"] == P["main"].format(k=1)
          and r["phrases"]["gpqa"] == judged_text("gpqa", s_up["rule"]["nvidia"]["gpqa"], sc["gpqa"], e_g_ind,
                                                  "not reproduced", e_tool=1.06)
          and r["phrases"]["mmlu_pro"] == judged_text("mmlu_pro", s_up["rule"]["nvidia"]["mmlu_pro"], sc["mmlu_pro"],
                                                      e_m_ind, "reproduced")
          and r["phrases"]["gpqa_after_search"] == P["not_reproduced_choices"], r["phrases"])
    r = run_rule(base, with_nvidia(s, sc, {"mmlu_pro": -1.5 * 2 * math.sqrt(2) * e_m, "gpqa": 0.0}))
    check("MMLU-Pro below by 1.5 allowed gaps: not reproduced, no net loss",
          not r["tests"]["mmlu_pro"]["reproduced"] and not r["tests"]["mmlu_pro"]["net_loss"])
    r = run_rule(base, with_nvidia(s, sc, {"mmlu_pro": -2.5 * 2 * math.sqrt(2) * e_m, "gpqa": 0.0}))
    check("MMLU-Pro below by 2.5 allowed gaps: a net loss, stop before step 2",
          r["tests"]["mmlu_pro"]["net_loss"] and r["next_step"].startswith("stop before step 2")
          and "net loss on mmlu_pro" in r["next_step"], r["next_step"])
    check("a not reproduced test carries the two sentences of the log search",
          "mmlu_pro_after_search" in r["phrases"])
    # IFBench's observation
    e_s, e_l = r0["scores"]["ifbench_strict"]["e"], r0["scores"]["ifbench_loose"]["e"]
    w = 2 * math.sqrt(2)

    def ifb(nvidia_ifbench, judged_ok=True):
        """s_ok with NVIDIA's IFBench figure placed relative to our two scores (both judged tests reproduced)."""
        s2 = copy.deepcopy(s_ok)
        s2["rule"]["nvidia"]["ifbench"] = nvidia_ifbench
        if not judged_ok:
            s2["rule"]["nvidia"]["gpqa"] = sc["gpqa"] - 3 * w * e_g
        return run_rule(base, s2)

    apart = sc["ifbench_loose"] - sc["ifbench_strict"]
    check("the invented IFBench scores are apart (loose above strict by more than both widths)",
          apart > w * (e_s + e_l), apart)
    nv_near_strict = sc["ifbench_strict"] - 0.3 * w * e_s
    gap = sc["ifbench_loose"] - nv_near_strict  # our loose score minus NVIDIA's figure
    r = ifb(nv_near_strict)
    obs = r["phrases"].get("ifbench_observation", "")
    check("observation: only the strict score near NVIDIA's; both readings written, never \"probably\"",
          r["ifbench"]["observation"] and r["ifbench"]["observation"]["near"] == "strict"
          and "This fits NVIDIA reporting the strict score; it would also fit the loose score if our setup scored "
              "about %.2f points above" % gap in obs and "probably" not in obs and r["ifbench"]["verdict"] is None
          and (r["ifbench"]["guard"] or {}).get("action") is None, obs)
    check("observation (strict): its sentence filled again here (the strict score's width, the gap: our loose "
          "score minus NVIDIA's figure)", abs(r["ifbench"]["observation"]["gap"] - gap) < 1e-9
          and obs == P["ifbench_observation_strict"].format(width="%.2f" % (w * e_if["strict"]), gap="%.2f" % gap), obs)
    nv_near_loose = sc["ifbench_loose"] + 0.3 * w * e_l
    gap = nv_near_loose - sc["ifbench_strict"]  # NVIDIA's figure minus our strict score
    r = ifb(nv_near_loose)
    obs = r["phrases"].get("ifbench_observation", "")
    check("observation: only the loose score near NVIDIA's; both readings written, never \"probably\"",
          r["ifbench"]["observation"] and r["ifbench"]["observation"]["near"] == "loose"
          and abs(r["ifbench"]["observation"]["gap"] - gap) < 1e-9
          and "This fits NVIDIA reporting the loose score; it would also fit the strict score if our setup scored "
              "about %.2f points below" % gap in obs and "which our two judged benchmarks would not show" in obs
          and "probably" not in obs, obs)
    check("observation (loose): its sentence filled again here (the loose score's width, the gap: NVIDIA's "
          "figure minus our strict score)",
          obs == P["ifbench_observation_loose"].format(width="%.2f" % (w * e_if["loose"]), gap="%.2f" % gap), obs)
    # the changes made after the measure: the gap and the four texts of the sentences, then their planted defects
    amended = {"main": ("A score counts as reproduced when it differs from NVIDIA's score by less than two standard "
                     "errors of the difference, sampling noise counted on both sides.",
                     "All differences, allowed ranges and widths are computed before rounding."),
            "scope": ("(the benchmark has had 300 prompts since April 2026)",),
            "livecodebench": ("more than a third of the tokens", "and some of our longest answers.")}
    earlier = {"main": "lies within two standard errors of its difference", "scope": "the benchmark has 300 prompts",
           "livecodebench": "about half of the tokens"}

    def amended_texts(phrases):
        return (all(w in phrases[k] for k, ws in amended.items() for w in ws)
                and not any(o in phrases[k] for k, o in earlier.items()))

    def amended_gap():
        o = ifb(nv_near_loose)["phrases"].get("ifbench_observation", "")
        return "about %.2f points below" % (nv_near_loose - sc["ifbench_strict"]) in o

    def refuses_other_text():
        try:
            v.reviewed(dict(s["phrases"], livecodebench="Another text."))
        except ValueError:
            return True
        return False
    check("the sentences carry the texts changed after the measure, not the earlier ones (the run's settings do)",
          amended_texts(r["phrases"]) and not amended_texts(s["phrases"]), r["phrases"])
    check("the loose observation's gap is NVIDIA's figure minus our strict score", amended_gap())
    check("a template with neither the earlier words nor the changed ones stops verdicts.py", refuses_other_text())
    check("a template that already has the changed words is kept as it is, its status noted once",
          v.reviewed(v.reviewed(s["phrases"])) == v.reviewed(s["phrases"])
          and v.reviewed(s["phrases"])["status"] == s["phrases"]["status"] + v.AMENDED_STATUS)
    planted = []

    def case(label, attr, fake, test):
        before = test()
        real = getattr(v, attr)
        setattr(v, attr, fake)
        try:
            after = test()
        except Exception as e:  # noqa: BLE001  (a crash also shows the defect)
            after = "crash: %r" % e
        finally:
            setattr(v, attr, real)
        planted.append((label, before is True and after is not True))
    case("the earlier gap (our loose score minus our strict one)", "observation_gap",
         lambda near, strict, loose, nvidia: loose - strict, amended_gap)
    case("the texts not applied", "reviewed", lambda p: dict(p), lambda: amended_texts(ifb(nv_near_loose)["phrases"]))
    real_reviewed = v.reviewed

    def keeps_other(p):
        try:
            return real_reviewed(p)
        except ValueError:
            return dict(p)
    case("a template with neither the earlier words nor the changed ones kept", "reviewed", keeps_other,
         refuses_other_text)
    for label, seen in planted:
        check("planted defect seen: " + label, seen)
    check("the guard does not play when only the strict score lies far below (the loose one near)",
          not r["ifbench"]["guard"]["both_below"] and r["ifbench"]["guard"]["action"] is None
          and r["ifbench"]["guard"]["strict_below_by"] > r["ifbench"]["guard"]["width_strict"]
          and "ifbench_guard" not in r["phrases"])
    r = ifb((sc["ifbench_loose"] + sc["ifbench_strict"]) / 2)
    check("no observation when neither score is near; the guard silent (the loose score above NVIDIA's)",
          r["ifbench"]["observation"] is None and not r["ifbench"]["near_strict"] and not r["ifbench"]["near_loose"]
          and r["ifbench"]["guard"]["action"] is None)
    r = ifb(sc["ifbench_strict"] - 0.3 * w * e_s, judged_ok=False)
    check("no observation when a judged test is not reproduced", r["ifbench"]["observation"] is None
          and r["ifbench"]["near_strict"])
    both = Pass(root, s, seed=7)
    both.answers["ifbench"] = {sd: [(a[0], a[0]) for a in both.answers["ifbench"][sd]] for sd in range(8)}
    sc_b = both.ours()
    s4 = with_nvidia(s, sc_b, {"mmlu_pro": 0.0, "gpqa": 0.0})
    s4["rule"]["nvidia"]["ifbench"] = sc_b["ifbench_strict"]
    r = run_rule(both, s4, "pass_both")
    check("no observation when both scores are near", r["ifbench"]["observation"] is None
          and r["ifbench"]["near_strict"] and r["ifbench"]["near_loose"])
    # the guard, its three invented cases and its frontiers
    r = ifb(sc["ifbench_loose"] + 1.5 * w * e_l)
    g = r["ifbench"]["guard"]
    check("guard: both scores below by more than their widths, the loose not by twice: read the logs, no stop",
          g["both_below"] and not g["loose_far_below"] and g["action"].startswith("read the logs")
          and any(a.startswith("IFBench's guard:") for a in r["actions"])
          and r["next_step"].startswith("both judged tests reproduced") and r["ifbench"]["observation"] is None
          and "ifbench_guard" in r["phrases"] and "ifbench_after_search" in r["phrases"]
          and "(strict by %.2f points, loose by %.2f)" % (g["strict_below_by"], g["loose_below_by"])
              in r["phrases"]["ifbench_guard"], g, r["next_step"])
    check("guard: after the log search, IFBench's own sentence, never \"reproduced\" nor \"not reproduced\"",
          r["phrases"]["ifbench_after_search"] == P["ifbench_after_search"]
          and all("reproduced" not in r["phrases"][k] for k in ("ifbench", "ifbench_guard", "ifbench_after_search")),
          r["phrases"].get("ifbench_after_search"))
    r = ifb(sc["ifbench_loose"] + 2.5 * w * e_l)
    g = r["ifbench"]["guard"]
    check("guard: the loose score below by more than twice its width: stop before step 2",
          g["loose_far_below"] and g["action"].startswith("stop before step 2")
          and r["next_step"].startswith("stop before step 2") and "ifbench" in r["next_step"], r["next_step"])
    r = ifb(sc["ifbench_loose"] + 2.5 * w * e_l, judged_ok=False)
    check("guard: the stop holds whatever the judged tests say (here GPQA not reproduced)",
          r["next_step"].startswith("stop before step 2") and "ifbench" in r["next_step"])
    gd = v.ifbench_guard(-w * 0.4, -w * 0.5, 0.4, 0.5, 0.0)  # below by exactly their widths
    check("guard frontier: below by exactly their widths does not play (strict >)",
          not gd["both_below"] and gd["action"] is None, gd)
    gd = v.ifbench_guard(-w * 0.4 - 1e-9, -w * 0.5 - 1e-9, 0.4, 0.5, 0.0)
    check("guard frontier: just beyond their widths plays", gd["both_below"] and not gd["loose_far_below"])
    gd = v.ifbench_guard(-3 * w * 0.5, -2 * w * 0.5, 0.4, 0.5, 0.0)  # loose below by exactly twice its width
    check("guard frontier: the loose score below by exactly twice its width is not a stop", not gd["loose_far_below"]
          and gd["both_below"], gd)
    gd = v.ifbench_guard(-3 * w * 0.5, -2 * w * 0.5 - 1e-9, 0.4, 0.5, 0.0)
    check("guard frontier: just beyond twice its width is a stop", gd["loose_far_below"]
          and gd["action"].startswith("stop"))
    gd = v.ifbench_guard(-w * 0.4 - 1.0, w * 0.5, 0.4, 0.5, 0.0)
    check("guard: the strict score alone far below, the loose one above NVIDIA's: no effect", gd["action"] is None
          and not gd["both_below"] and not gd["loose_far_below"])
    gd = v.ifbench_guard(-2.6, -2.4, 1.0, 0.4, 0.0)  # e_strict above twice e_loose
    check("guard: the loose score below by more than twice its width stops, the strict one not below its own width",
          gd["loose_far_below"] and not gd["both_below"] and gd["action"].startswith("stop"), gd)
    files_pass = Pass(root, s)  # the same case on files: loose 70.00 with e 0, strict 69.75 with e 0.125
    files_pass.answers["ifbench"] = {sd: [((q >= 4 or sd > 0) and q < 140, q < 140) for q in range(N["ifbench"])]
                              for sd in range(8)}
    files_settings = copy.deepcopy(s_ok)
    files_settings["rule"]["nvidia"]["ifbench"] = 70.05
    r = run_rule(files_pass, files_settings, "pass_wide_strict")
    g = r["ifbench"]["guard"]
    check("guard on files, e_strict above twice e_loose: the loose score below by more than twice its width stops "
          "before step 2, without the guard's sentence",
          r["valid"] and g["loose_far_below"] and not g["both_below"]
          and r["next_step"].startswith("stop before step 2") and "ifbench" in r["next_step"]
          and "ifbench_guard" not in r["phrases"], g, r["next_step"])
    check("on the same files: the strict score near, the loose one below NVIDIA's: no observation (its sentence "
          "would say \"about 0.25 points above\")",
          r["ifbench"]["near_strict"] and not r["ifbench"]["near_loose"] and r["ifbench"]["observation"] is None
          and r["ifbench"]["observation_withheld"] and "ifbench_observation" not in r["phrases"], r["ifbench"])

    # the other score on the side the observation's sentence names; frontiers on the function
    check("side frontier: the loose score above NVIDIA's by exactly its width does not let the strict sentence be "
          "written (strict >); just beyond, it does",
          not v.observation_side_ok("strict", 0.0, w * 0.5, w * 0.4, w * 0.5, 0.0)
          and v.observation_side_ok("strict", 0.0, w * 0.5 + 1e-9, w * 0.4, w * 0.5, 0.0))
    check("side frontier: the strict score below NVIDIA's by exactly its width does not let the loose sentence be "
          "written; just beyond, it does",
          not v.observation_side_ok("loose", -w * 0.4, 0.0, w * 0.4, w * 0.5, 0.0)
          and v.observation_side_ok("loose", -w * 0.4 - 1e-9, 0.0, w * 0.4, w * 0.5, 0.0))
    check("side: each sentence looks at the other score only (the strict one for the loose sentence, and back)",
          not v.observation_side_ok("strict", -5.0, -1.0, 0.1, 0.1, 0.0)
          and v.observation_side_ok("strict", -5.0, 1.0, 0.1, 0.1, 0.0)
          and not v.observation_side_ok("loose", 5.0, 0.0, 0.1, 0.1, 0.0)
          and v.observation_side_ok("loose", -1.0, 9.0, 0.1, 0.1, 0.0))

    def side_case(name, strict_k, loose_k, place):
        """A pass whose IFBench answers give these k (right answers out of 8, per question), the judged tests
        reproduced, and NVIDIA's IFBench figure put by place(strict, loose, width_strict, width_loose)."""
        p = Pass(root, s)
        p.answers["ifbench"] = {sd: [(sd < strict_k[q], sd < loose_k[q]) for q in range(N["ifbench"])]
                                for sd in range(8)}
        sc_p = p.ours()
        w_s = w * v.e_repeats(strict_k, 8)
        w_l = w * v.e_repeats(loose_k, 8)
        s_p = copy.deepcopy(s_ok)
        s_p["rule"]["nvidia"]["ifbench"] = place(sc_p["ifbench_strict"], sc_p["ifbench_loose"], w_s, w_l)
        return run_rule(p, s_p, name), sc_p, w_s, w_l

    # the strict score near, the loose one below NVIDIA's (by more than its width, less than twice: no stop)
    k_l = [8] * 139 + [7] + [0] * (N["ifbench"] - 140)
    k_s = [8] * 138 + [7, 7] + [0] * (N["ifbench"] - 140)
    r, sc_p, w_s, w_l = side_case("pass_side_strict", k_s, k_l, lambda st, lo, ws, wl: (max(st - ws, lo + wl) + min(
        st + ws, lo + 2 * wl)) / 2)
    ib = r["ifbench"]
    check("side: the strict score near, the loose one below NVIDIA's (no stop): IFBench's line alone",
          r["valid"] and ib["near_strict"] and not ib["near_loose"] and ib["loose"] < ib["nvidia"]
          and ib["observation"] is None and ib["observation_withheld"] and not ib["guard"]["both_below"]
          and not ib["guard"]["loose_far_below"] and "ifbench_observation" not in r["phrases"] and "ifbench" in r["phrases"]
          and r["next_step"].startswith("both judged tests reproduced"), ib, r["next_step"])
    # the loose score near, the strict one above NVIDIA's
    k_s2 = [8] * 139 + [0] * (N["ifbench"] - 139)
    k_l2 = [8] * 139 + [4] + [0] * (N["ifbench"] - 140)
    r, sc_p, w_s, w_l = side_case("pass_side_loose", k_s2, k_l2, lambda st, lo, ws, wl: (max(lo - wl, st - 1.0)
                                                                                         + st) / 2)
    ib = r["ifbench"]
    check("side: the loose score near, the strict one above NVIDIA's: IFBench's line alone",
          r["valid"] and ib["near_loose"] and not ib["near_strict"] and ib["strict"] > ib["nvidia"]
          and ib["observation"] is None and ib["observation_withheld"] and "ifbench_observation" not in r["phrases"]
          and r["next_step"].startswith("both judged tests reproduced"), ib, r["next_step"])
    nv_text = "%.2f" % s["rule"]["nvidia"]["ifbench"]
    check("IFBench's sentences name the figure the rule compares with (rule.nvidia.ifbench)",
          all(nv_text in P[k] for k in ("ifbench_line", "ifbench_guard", "ifbench_observation_strict",
                                         "ifbench_observation_loose")) and nv_text in P["rerun"]["ifbench_line_after"],
          nv_text)
    published = {k: x for k, x in s["phrases"].items() if k not in ("notes", "status", "frozen_by_author")}
    check("no sentence of the settings says \"probably\"", "probably" not in json.dumps(published))

    # failures of a pass's checks: nothing is published
    def failed(mutate, check_name, pass_name):
        p = Pass(root, s)
        mutate(p)
        res = run_rule(p, s_ok, pass_name)
        return (not res["valid"]) and res["phrases"] is None and res["next_step"].startswith("failure"), res, check_name

    cases = [
        (lambda p: setattr(p, "drop_line", ("gpqa", 3)), "answers_complete", "an answer missing in one GPQA seed"),
        (lambda p: p.finish.__setitem__(("ifbench", 2, 4), None), "no_error",
         "an answer without a finish reason (an error answered empty)"),
        (lambda p: p.log_lines["gpqa"].append("ERROR BadRequestError after 2 retries, returning empty response: x"),
         "no_error", "the tool's log reports an empty answer after repeated errors"),
        (lambda p: p.rc.__setitem__("ifbench", 1), "no_error", "a launch ended with exit code 1"),
        (lambda p: p.metric_shift.__setitem__("gpqa", 0.0011), "tool_scores_found_again",
         "the tool's GPQA score 0.0011 point away from ours"),
        (lambda p: setattr(p, "no_results_yml", "mmlu_pro"), "tool_scores_found_again",
         "results.yml missing for MMLU-Pro"),
        (lambda p: setattr(p, "drop_line", ("mmlu_pro_seed1", 1)), "second_sample_exists",
         "the second sample has one answer less"),
        (lambda p: p.record_changes.__setitem__("seed1.input_used", False), "second_sample_exists",
         "the second sample did not answer its input file"),
        (lambda p: setattr(p, "leftover_async", "gpqa"), "answers_complete", "a seed still has its -async file"),
        (lambda p: p.server_args.__setitem__("mamba_cache_philox_rounds", 0), "server",
         "the server ran with 0 Philox rounds"),
        (lambda p: p.server_args.__setitem__("gpu_memory_utilization", 0.9), "server",
         "the server ran with an option that is not expected"),
        (lambda p: setattr(p, "cvt_rs", False), "server", "no kernel with stochastic rounding"),
        (lambda p: p.record_changes.__setitem__("datasets.gpqa.md5", {"x": "y"}), "datasets",
         "GPQA's cache md5 differ"),
        (lambda p: p.record_changes.__setitem__("datasets.prepared_again_same", False), "datasets",
         "the launches' own preparation gave other files"),
        (lambda p: p.record_changes.__setitem__("server.kind", "fake"), "server",
         "a fake server outside a trial pass"),
        (lambda p: p.record_changes.__setitem__("datasets.ifbench.md5", "0" * 32), "datasets",
         "IFBench's file md5 differs"),
        (lambda p: p.record_changes.__setitem__("datasets.prepared", {
            **p.s["datasets"]["prepared"], "gpqa/diamond.jsonl": {"lines": N["gpqa"] - 1, "md5": "1" * 32}}),
         "datasets", "a prepared file with one line less"),
        (lambda p: p.record_changes.__setitem__("datasets.prepared", {
            **p.s["datasets"]["prepared"], "ifbench/test.jsonl": {"lines": N["ifbench"], "md5": "2" * 32}}),
         "datasets", "a prepared file's md5 differs"),
        (lambda p: p.record_changes.__setitem__("datasets.gpqa.revisions",
                                                [p.s["datasets"]["gpqa"]["revision"], "0" * 40]),
         "datasets", "two revision folders for GPQA"),
    ]
    for i, (mut, name, label) in enumerate(cases):
        ok, res, _ = failed(mut, name, "pass_f%d" % i)
        check("failure: %s -> %s fails, nothing published" % (label, name), ok and name in res["failed_checks"],
              res["failed_checks"])
    ok, res, _ = failed(lambda p: setattr(p, "swap", ("gpqa", 5)), "reading", "pass_swap")
    check("failure: the GPQA repeats do not list the questions in the same order", ok and res["reading_errors"],
          res["reading_errors"])
    ok, res, _ = failed(lambda p: setattr(p, "no_last_newline", ("gpqa", 0)), "reading", "pass_nl")
    check("failure: an output file whose last line has no end of line", ok and res["reading_errors"],
          res["reading_errors"])
    ok, res, _ = failed(lambda p: p.record_changes.__setitem__("seed1.draw_seed", p.s["seed1"]["draw_seed"] + 1),
                        "reading", "pass_drawseed")
    check("failure: the second sample drawn with another seed (a reading error alone, no check failed)",
          ok and not res["failed_checks"]
          and res["reading_errors"] == ["mmlu_pro_seed1: drawn with another seed than the settings'"],
          res["failed_checks"], res["reading_errors"])
    ok, res, _ = failed(lambda p: setattr(p, "swap", ("mmlu_pro_seed1", 1)), "second_sample_exists", "pass_order")
    check("failure: the second sample's answers not in the order of the drawn questions -> second_sample_exists "
          "fails, a reading error named", ok and "second_sample_exists" in res["failed_checks"]
          and "mmlu_pro_seed1: its questions are not the drawn ones" in res["reading_errors"], res["reading_errors"])
    s_nf = copy.deepcopy(s_ok)
    s_nf["datasets"]["mmlu_pro"]["md5"] = None
    s_nf["datasets"]["prepared"]["gpqa/diamond.jsonl"]["md5"] = None
    res = run_rule(Pass(root, s_nf), s_nf, "pass_notfrozen")
    check("failure: dataset md5 not frozen in the settings, outside a trial pass",
          not res["valid"] and res["phrases"] is None and "datasets" in res["failed_checks"]
          and sorted(res["checks"]["datasets"]["problems"]) == ["gpqa/diamond.jsonl md5 not frozen in the settings",
                                                                "mmlu_pro cache md5 not frozen in the settings"],
          res["checks"]["datasets"]["problems"])
    p = Pass(root, s_nf)
    p.record_changes["trial"] = True
    res = run_rule(p, s_nf, "pass_notfrozen_trial")
    check("a trial pass accepts md5 not yet frozen (stage 0 writes them)", res["valid"], res["failed_checks"])
    lim = 5
    p = Pass(root, s)
    for launch in ("mmlu_pro", "gpqa", "ifbench"):
        p.answers[launch] = {sd: a[:lim] for sd, a in p.answers[launch].items()}
    p.idx = p.idx[:lim]  # NeMo Skills' max_samples keeps the first lines of the drawn file
    p.answers["mmlu_pro_seed1"] = {1: p.answers["mmlu_pro_seed1"][1][:lim]}
    p.answers["mmlu_pro_seed1"][1][0] = not p.answers["mmlu_pro"][0][p.idx[0]]  # one disagreement at least
    p.record_changes.update({"trial": True, "limit_samples": lim})
    res = run_rule(p, s_ok, "pass_limit")
    check("a trial pass with limit_samples 5: 5 answers per seed expected, valid, its verdict without value",
          res["valid"] and res["checks"]["answers_complete"]["per_seed"]["gpqa"] == {sd: lim for sd in range(8)}
          and res["checks"]["answers_complete"]["per_seed"]["mmlu_pro_seed1"] == {1: lim}
          and "no value" in res.get("note", ""), res["failed_checks"], res["reading_errors"])
    common5 = [(jj, i) for jj, i in enumerate(p.idx) if i < lim]
    d5 = sum(p.answers["mmlu_pro_seed1"][1][jj] != p.answers["mmlu_pro"][0][i] for jj, i in common5)
    check("the same trial pass: MMLU-Pro's e computed as at the measure, on the common questions and the seed-0 "
          "answers the pass has (a value without weight)", common5 and d5 >= 1
          and abs(res["scores"]["mmlu_pro"]["e"] - v.e_second_sample(d5, len(common5), lim)) < 1e-12,
          res["scores"]["mmlu_pro"].get("e"), d5, len(common5))
    p = Pass(root, s)
    p.metric_shift["gpqa"] = 0.0009
    res = run_rule(p, s_ok, "pass_tol")
    check("the tool's score 0.0009 point away is found again (tolerance 0.001)", res["valid"], res["failed_checks"])
    p = Pass(root, s)
    p.finish[("gpqa", 1, 2)] = "length"
    res = run_rule(p, s_ok, "pass_cut")
    check("an answer cut at the token limit is not an error, it counts as graded",
          res["valid"] and res["checks"]["no_error"]["per_launch"]["gpqa"]["cut_at_limit"] == 1)
    p = Pass(root, s)
    p.log_lines["mmlu_pro"].append("INFO Retrying request to /chat/completions in 0.4 seconds")
    res = run_rule(p, s_ok, "pass_retry")
    check("a retry that ended well is counted, not an error", res["valid"]
          and res["checks"]["no_error"]["per_launch"]["mmlu_pro"]["log_retry_lines"] == 1)
    p = Pass(root, s)
    p.log_lines["ifbench"].append("WARNING check_following failed for an instruction")
    res = run_rule(p, s_ok, "pass_grader")
    check("an exception of IFBench's grader is counted under its name, for the log reading",
          res["checks"]["no_error"]["per_launch"]["ifbench"]["grader_exceptions"] == 1
          and res["checks"]["no_error"]["per_launch"]["gpqa"]["grader_exceptions"] == 0,
          res["checks"]["no_error"]["per_launch"]["ifbench"])
    p = Pass(root, s)
    counted = {"finished_before": 10.0, "finished_after": 2345.0, "answers_before": {"gpqa": 0},
               "answers_after": {"gpqa": 2333}, "finished_during": 2335.0, "answers_written": 2333, "sent_again": 2.0}
    p.record_changes["server_requests"] = counted
    res = run_rule(p, s_ok, "pass_sent_again")
    check("the requests sent again, counted on the server's side, kept as an internal check: the pass "
          "valid, no sentence about them", res["valid"] and res["requests_sent_again"] == counted
          and not any(w_ in json.dumps(res["phrases"]).lower() for w_ in ("sent again", "retr", "relaunch")),
          res["requests_sent_again"])
    # a trial pass against the fake server (stage 0): the server check is not applicable there only
    p = Pass(root, s)
    p.record_changes.update({"server.kind": "fake", "trial": True})
    res = run_rule(p, s_ok, "pass_trial")
    check("trial pass with the fake server: valid, the verdict marked without value",
          res["valid"] and res["checks"]["server"]["ok"] is None and "no value" in res.get("note", ""))
    # the rule computed again from the files, by the command line, gives the same result
    d = base.write("pass_cli")
    s_path = os.path.join(work, "settings_ok.json")
    with open(s_path, "w") as f:
        json.dump(s_ok, f)
    out_path = os.path.join(work, "verdict_cli.json")
    cp = subprocess.run([sys.executable, "-I", "-B", os.path.join(HERE, "verdicts.py"), d, "--settings", s_path,
                         "--out", out_path], capture_output=True, text=True,
                        env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
    with open(out_path) as f:
        from_cli = json.load(f)
    again = json.loads(json.dumps(v.rule(d, s_ok), sort_keys=True))
    check("command line: exit 0 on a valid pass, same result as in process", cp.returncode == 0 and from_cli == again,
          cp.returncode, cp.stderr[-300:])
    printed = cp.stdout
    check("command line prints no question text", "invented question" not in printed and "invented prompt" not in
          printed)
    # the publishable verdict
    def pub_ok(out):
        try:
            pub = v.publishable(out)
        except ValueError:
            return False
        want = json.loads(json.dumps(out))
        want.pop("requests_sent_again", None)
        want["phrases"].pop("status", None)
        return pub == want and "requests_sent_again" not in pub and "status" not in pub["phrases"] \
            and "invented question" not in json.dumps(pub) and "invented prompt" not in json.dumps(pub)

    def refuses(out, words):
        try:
            v.publishable(out)
        except ValueError as e:
            return words in str(e)
        return False
    check("the publishable verdict: the same without requests_sent_again and phrases.status, no question",
          "requests_sent_again" in from_cli and "status" in from_cli["phrases"] and pub_ok(from_cli))
    check("publishable: refused: a trial pass", refuses(dict(from_cli, trial=True), "only the measure's valid verdict"))
    check("publishable: refused: an invalid pass", refuses(dict(from_cli, valid=False),
                                                           "only the measure's valid verdict"))
    earlier = json.loads(json.dumps(from_cli))
    earlier["phrases"]["scope"] = earlier["phrases"]["scope"].replace(v.AMENDED_TEXTS[1][2], v.AMENDED_TEXTS[1][1])
    check("publishable: refused: the earlier sentences (verdict.json of the measure)",
          refuses(earlier, "not the ones changed after the measure"))
    check("publishable: refused: a string outside the known fields (a question put in another field)",
          refuses(dict(from_cli, ifbench=dict(from_cli["ifbench"], note="invented question 3")), "outside the known"))
    pub_path, again_path = os.path.join(work, "verdict_public.json"), os.path.join(work, "verdict_public_again.json")
    cp2 = subprocess.run([sys.executable, "-I", "-B", os.path.join(HERE, "public_verdict.py"), out_path, pub_path],
                         capture_output=True, text=True, env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
    with open(pub_path) as f:
        written = f.read()
    check("public_verdict.py writes it as verdicts.py writes a verdict (keys sorted, indent 1)",
          cp2.returncode == 0 and written == json.dumps(v.publishable(from_cli), indent=1, sort_keys=True),
          cp2.stderr[-300:])
    cp3 = subprocess.run([sys.executable, "-I", "-B", os.path.join(HERE, "public_verdict.py"), out_path, pub_path],
                         capture_output=True, text=True, env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
    with open(pub_path) as f:
        same = f.read() == written
    check("public_verdict.py never writes over a file", cp3.returncode != 0 and same, cp3.stderr[-200:])
    with open(os.path.join(work, "verdict_before.json"), "w") as f:
        json.dump(earlier, f)
    cp4 = subprocess.run([sys.executable, "-I", "-B", os.path.join(HERE, "public_verdict.py"),
                          os.path.join(work, "verdict_before.json"), again_path], capture_output=True, text=True,
                         env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
    check("public_verdict.py refuses the earlier sentences, writes nothing", cp4.returncode != 0
          and not os.path.exists(again_path) and "not the ones changed after the measure" in cp4.stderr,
          cp4.stderr[-200:])
    planted_d = []
    for label, attr, fake, test in (
            ("the internal fields kept", "INTERNAL", (), lambda: pub_ok(from_cli)),
            ("any string accepted (the strings not looked at)", "_strings", lambda x, path=(): iter(()),
             lambda: refuses(dict(from_cli, ifbench=dict(from_cli["ifbench"], note="invented question 3")),
                             "outside the known")),
            ("the earlier sentences accepted", "AMENDED_TEXTS", (),
             lambda: refuses(earlier, "not the ones changed after the measure"))):
        before = test()
        real = getattr(v, attr)
        setattr(v, attr, fake)
        try:
            after = test()
        except Exception as e:  # noqa: BLE001  (a crash also shows the defect)
            after = "crash: %r" % e
        finally:
            setattr(v, attr, real)
        planted_d.append((label, before is True and after is not True))
    for label, seen in planted_d:
        check("planted defect seen (publishable verdict): " + label, seen)
    nbad = 0
    for name, ok, details in checks:
        print("%-100s %s %s" % (name[:100], "ok" if ok else "FAILED", " ".join(str(x) for x in details)[:200]
                                if not ok else ""))
        nbad += not ok
    print("%d checks, %d failed" % (len(checks), nbad))
    sys.exit(1 if nbad else 0)


if __name__ == "__main__":
    main()
