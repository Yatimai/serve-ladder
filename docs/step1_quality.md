# Step 1. Quality: is this the model NVIDIA published?

Before measuring a cost, this step checks that the installation serves the model NVIDIA published: NVIDIA's own
evaluation tool and settings are run against our server, and the scores are compared with those of the model card.

## Result

With NVIDIA's own evaluation tool and settings (NeMo Evaluator, nemo-skills container 26.03), our serving setup (vLLM 0.34.0 on one B200) reproduces NVIDIA's published scores for NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4 on 2 of 2 benchmarks (MMLU-Pro, GPQA Diamond without tools). A score counts as reproduced when it differs from NVIDIA's score by less than two standard errors of the difference, sampling noise counted on both sides. All differences, allowed ranges and widths are computed before rounding. IFBench, measured in the same run, is reported below without a verdict.

- MMLU-Pro: NVIDIA 83.33, ours 83.65 (standard error 0.17, estimated from a second sample on 2,000 random questions), difference +0.32, allowed ±0.48: reproduced.
- GPQA Diamond: NVIDIA 79.42, ours 79.67 (standard error 0.62; the evaluation tool's own estimate, from the spread of its 8 runs: 0.76), difference +0.25, allowed ±1.77: reproduced.
- IFBench gets no verdict: NVIDIA's card gives 73.30 for "IFBench (prompt)" without saying whether this is the strict or the loose prompt-level score. Ours: strict 63.01 (standard error 0.64), loose 72.24 (standard error 0.65).

Observation, not a verdict: our loose score lies within 1.83 points of NVIDIA's 73.30 (two standard errors of the difference, the width used for the two judged benchmarks) and our strict score does not. This fits NVIDIA reporting the loose score; it would also fit the strict score if our setup scored about 10.29 points below NVIDIA's on IFBench alone, which our two judged benchmarks would not show. We cannot tell which, so this is not counted as a reproduction.

The standard error is the noise of sampling the answers, the questions being fixed. GPQA Diamond and IFBench have
eight answers per question, and the error comes from their spread, question by question. MMLU-Pro has one answer per question: 2,000 of its questions, drawn at random, were answered a second
time, and the error comes from how often the two answers disagree. The rule uses these errors (`e_repeats` and
`e_second_sample` in `step1_quality/verdicts.py`); for GPQA Diamond the evaluation tool's own estimate is given
beside.

## Scope

NVIDIA's public evaluation config targets NVIDIA's hosted endpoint; for self-hosting this NVFP4 it suggests vLLM 0.15.1 on four GPUs, with stochastic-rounding variables that public vLLM 0.15.1 does not read. NVIDIA does not say which setup produced the model card's scores. The config sends one request at a time per repeat (eight at once for the 8-repeat benchmarks, one for MMLU-Pro), one benchmark after another. We serve on one B200 with vLLM 0.34.0, prefix caching and chunked prefill on, about 396 requests running at once on average (server counters), the three benchmarks together. MMLU-Pro has one answer per question, the two others eight. IFBench uses the 294-prompt file of commit c6767a19, the one in NVIDIA's container (the benchmark has had 300 prompts since April 2026).

The server's options:
`--kv-cache-dtype fp8 --mamba-ssm-cache-dtype float16 --enable-mamba-cache-stochastic-rounding --mamba-cache-philox-rounds 5 --max-model-len 262144 --reasoning-parser-plugin <model folder>/super_v3_reasoning_parser.py --reasoning-parser super_v3 --max-num-seqs 512 --max-num-batched-tokens 16384 --enable-chunked-prefill`
(`step1_quality/nemo_eval_settings_frozen.json`, `server.args`).

We left out LiveCodeBench, also on NVIDIA's card: it grades the generated programs under a time limit, so its score also depends on the speed of the machine that runs them, and a gap would not tell our serving from our grading machine; it would also have made up more than a third of the tokens to generate. We thereby lose our only coding benchmark and some of our longest answers.

Answers cut at the limit of 131,072 tokens, the limit of NVIDIA's settings, are graded as they are by the tool:
75 for MMLU-Pro
(15 in its second
sample), 33 for GPQA Diamond,
17 for IFBench.

## What is published

- `data/step1/verdict_public.json`: the verdict of the measurement, as `verdicts.py` computed it from the tool's answer
  files and `public_verdict.py` reduced it: scores, standard errors, checks, sentences. The answer files are not
  published: they hold the questions of the benchmarks, and GPQA asks that its questions stay off the web.
- `step1_quality/`: the Modal app that runs NVIDIA's tool against the server (`modal_nemo_eval.py`, with
  `nemo_eval_core.py`), its launcher (`launch_nemo_eval.py`), the rule of the verdict (`verdicts.py`), the settings
  (`nemo_eval_settings.json` before the first stage, a stage without a GPU that checks the tool's versions and
  records the fingerprints of the datasets' files; `nemo_eval_settings_frozen.json` with the values that stage
  recorded, used by the measurement), the config files given to the tool (`nemo_configs/`, made by `make_nemo_configs.py`
  from the files NVIDIA's launcher writes, `nvidia_launcher_0.2.6/`), and the tests.

The sentences of the verdict and its rule were written before the measurement. Five changes were made to the
sentences after it: four wordings (`AMENDED_TEXTS` in `verdicts.py`, which holds both versions) and the distance
printed in IFBench's observation, 10.29 points, now counted from NVIDIA's figure (`observation_gap`). No score,
standard error or verdict changed.

## Running the tests

```
python3 -I -B step1_quality/test_verdicts.py <empty work folder>
python3 -I -B step1_quality/test_nemo_eval_parts.py <empty work folder>
python3 -I -B step1_quality/test_launch_nemo_eval.py <empty work folder>     # needs the modal package
python3 -I -B step1_quality/test_fake_and_probe.py <empty work folder>       # needs aiohttp and the modal package
```

Running the measurement itself needs a Modal account, one B200 for about four and a half hours, and access to the
gated GPQA dataset.
