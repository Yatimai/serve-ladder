"""serve-ladder, step 1: our four settings files for NVIDIA's tool, written from the files that NVIDIA's
launcher 0.2.6 writes at its own dry run, and the list of every difference between them.

The launcher's files (nvidia_launcher_0.2.6/, one per test) are the config_ef.yaml that `nemo-evaluator-launcher run
--dry-run` of 27/11 encoded in base64 in its run.sh scripts (its output folder
results_nvidia_nemotron_3_super_120b_a12b/20261127_102920-8c283beab11b1837/<task>/run.sh, md5 bac14cda8aec6649c1fd38
db35d1090b for nemo_skills.ns_mmlu_pro.1, 897fe556e41f24865e2a4f750901453f for nemo_skills.ns_gpqa.0,
d351d21b9b747f593e5de7c66d3a520a for ns_ifbench.4), decoded byte for byte, but for a local folder's path,
replaced by /tmp/work in three places of each file.
The only changes (the address, the model's name, the key's name, parallelism, the output folder), plus the
fourth file, MMLU-Pro's second sample, made from MMLU-Pro's: its input file and its seed, passed through the
tool's extra arguments, which NeMo Skills puts after its own (pipeline/utils/eval.py lines 466 to 470, then
generation.py: the override arguments last), as NVIDIA's own ++prompt_config already does. Stage-only changes
(limit_samples, max_new_tokens, and stage 0's resume test parallelism) are made in the container by
nemo_eval_core.stage_config and listed there.
parallelism, proposed (the parts fixed in pages before the measure, with estimated answer lengths; to be fixed
again with E1's page count): 5,902 pages (20/11) at about 13.5 to 14.5 pages per
request in flight (half the final length of attention pages, plus 10 to 15 for the Mamba state) hold about 420
requests; 500 are asked so the server stays full when a test ends, split by each test's share of the tokens (MMLU-Pro
57 M, GPQA 20 M, the second sample 9.5 M, IFBench 7 M), multiples of 8 for the 8-repeat tests (line 38 of the tool's
framework.yml divides a test's parallelism between its repeats): MMLU-Pro 300, GPQA 104 (13 per seed), IFBench 40
(5 per seed), second sample 56. Each part then holds about 170 to 190 thousand tokens per slot, so the four end at
about the same time.
Usage (PyYAML: the PC's system python has it):
  PYTHONDONTWRITEBYTECODE=1 python3 -I -B make_nemo_configs.py write    (writes nemo_configs/, prints the md5)
  PYTHONDONTWRITEBYTECODE=1 python3 -I -B make_nemo_configs.py check    (exit 0 if our files are exactly the
                                                                          launcher's with the changes below)
"""
import json
import os
import sys

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import nemo_eval_core as core  # noqa: E402

NVIDIA = {"mmlu_pro": "nemo_skills.ns_mmlu_pro.config_ef.yaml", "gpqa": "nemo_skills.ns_gpqa.config_ef.yaml",
          "ifbench": "ns_ifbench.config_ef.yaml", "mmlu_pro_seed1": "nemo_skills.ns_mmlu_pro.config_ef.yaml"}
PARALLELISM = {"mmlu_pro": 300, "gpqa": 104, "ifbench": 40, "mmlu_pro_seed1": 56}
URL = "http://127.0.0.1:8001/v1/chat/completions"
MODEL = "super"
KEY_NAME = "SERVE_LADDER_DUMMY_KEY"
SEED1_INPUT = "/root/m1/mmlu_pro_seed1_2000.jsonl"
SEED1_ARGS = ("++prompt_config=eval/aai/mcq-10choices-boxed ++input_file=%s ++inference.random_seed=1" % SEED1_INPUT)


def changes(name):
    """{dotted path: new value} of one of our files against the launcher's."""
    out = {"target.api_endpoint.url": URL, "target.api_endpoint.model_id": MODEL,
           "target.api_endpoint.api_key_name": KEY_NAME, "config.params.parallelism": PARALLELISM[name],
           "config.output_dir": "%s/%s" % (core.OUT_ROOT, name)}
    if name == "mmlu_pro_seed1":
        out["config.params.extra.args"] = SEED1_ARGS
    return out


def load(path):
    with open(path) as f:
        return yaml.safe_load(f)


def build(name):
    ours = json.loads(json.dumps(load(os.path.join(HERE, "nvidia_launcher_0.2.6", NVIDIA[name]))))
    for k, v in changes(name).items():
        core.set_path(ours, k, v)
    return ours


def differences(name):
    theirs = load(os.path.join(HERE, "nvidia_launcher_0.2.6", NVIDIA[name]))
    ours = load(os.path.join(HERE, "nemo_configs", name + ".config_ef.yaml"))
    return core.config_differences(theirs, ours)


def main(argv):
    what = argv[0] if argv else "check"
    if what == "write":
        os.makedirs(os.path.join(HERE, "nemo_configs"), exist_ok=True)
        for name in NVIDIA:
            path = os.path.join(HERE, "nemo_configs", name + ".config_ef.yaml")
            with open(path, "w") as f:
                yaml.safe_dump(build(name), f, default_flow_style=False, sort_keys=True)
            print("%s  %s" % (core.md5_file(path), os.path.relpath(path, HERE)))
        return 0
    bad = 0
    for name in NVIDIA:
        diffs = differences(name)
        want = changes(name)
        theirs = load(os.path.join(HERE, "nvidia_launcher_0.2.6", NVIDIA[name]))
        expected = sorted((k, _get(theirs, k), v) for k, v in want.items())
        same = [list(d) for d in diffs] == [list(d) for d in expected]
        bad += not same
        print("%-15s %s, %d differences with the launcher's %s:" % (name, "as declared" if same else "NOT AS DECLARED",
                                                                     len(diffs), NVIDIA[name]))
        for path, a, b in diffs:
            print("    %s: %r -> %r" % (path, a, b))
    return 1 if bad else 0


def _get(d, dotted):
    cur = d
    for k in dotted.split("."):
        cur = cur.get(k, "<absent>") if isinstance(cur, dict) else "<absent>"
    return cur


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
