# The published data

`data/` holds the records the published tables are rebuilt from, and nothing else: no prompt, no answer of the
model, no raw log but the ten lines of a test fixture listed below. Each folder is a white-list copy of a run
folder. For steps 2 and 4, the first lines of
`step2_cost/public_copy.py` and `step4_remedies/public_copy4.py` list every field kept. Step 3's folder holds
`state.json` (the blocks done, the router's version), `settings.json` (the settings that make the result, the
loads, the schedule) and, per block, `summary.json` (kind, setup, vLLM version, and for each run its load and, but
for the block of the profile, its counts and its text set); its block without the step recorder also holds one file
per run (the client's results: times to first token, total times, lengths, the count of requests completed, token
totals, duration, gaps between tokens; its times are rounded to the nanosecond, like those of steps 2 and 4); its
block with the step recorder also holds, for both of its runs, what `public_copy4.py` keeps for the run at the load
9.42 of such a block (the clock times of its runs, the client's results with the send times and the gaps between
tokens, the recorder's files). Step 3's folder does not list the warm-up: `summary.json` lists the runs only, and
the recorder's files hold no line that names a request of the warm-up (the engine steps of that minute stay, with
their request numbers).

| folder | what it is | read by |
|---|---|---|
| `data/step1/verdict_public.json` | step 1's verdict: scores, standard errors, checks, sentences | `step2_cost/summarize_cost.py` |
| `data/step1/server_start_lines_20261120.log` | a test fixture: ten lines of the log of an earlier server (kernels chosen, options, cache size), which two tests of step 1 read; it is not the server of step 1's verdict | `step1_quality/test_nemo_eval_parts.py`, `test_fake_and_probe.py` |
| `data/step2/step2_machine1_20261201_1`, `step2_machine2_20261202_1` | step 2's two machines | `step2_cost/summarize_cost.py` |
| `data/step3/step3_measure_machine1` | step 3's machine: the block with the step recorder, the block without it, the block of the profile | `step3_tail/gap_tables.py`, `ab_check.py`, `write_tables.py` |
| `data/step3/tables_given/kernel_table.json` | table D's numbers, from a profile that is not published | `step3_tail/write_tables.py` |
| `data/step4/step2_machine1_20261201_1` | step 2's first machine again, laid out as step 4's programs read a machine: the reference of every remedy | `step4_remedies/summarize_remedies.py` |
| `data/step4/step4_size_machine1` | the run that measures the chunk size | the same |
| `data/step4/step4_chunks_machine1` | the smaller chunks (1,024 tokens) | the same |
| `data/step4/step4_split_machine1` | the split | the same |
| `data/step4/step4_routing_1024_machine1` | chunks of 1,024 tokens with the routing | the same |
| `data/step4/step4_routing_1280_machine1`, `step4_routing_1280_machine2` | the winner's two machines | the same |

## Reading a folder

- Steps 3 and 4: one folder per block, `block_<NN>_<setup>`, numbered from 0 in the order of the folder's
  schedule (`settings.json`); a block that was not run has no folder, and `state.json` says why. In a block,
  `summary.json` and one file per run, `level_<NN>_m<load>.json` (`m7p92` is the load 7.92). `level_01` is the
  warm-up, which has no file.
- Step 2: one folder per block, named by its kind and its rank (`search_1`, `margin_1` to `margin_5`), with
  `block_summary.json` and one file per run that counts.
- In a machine's record, `margin_loads` names the loads of the grid around the search's result: `L` the heaviest
  load that held in the search, `Lp` the next lighter one, `Lpp` the one after, `H` the next heavier one. `C1` and
  `C2` are the two checks of `bench/check_bench.py` on every run: the trace replayed as written and on time, and
  the client's counts in agreement with the server's own counters.
- The load `m` is the factor by which the trace's times are stretched: the smaller, the heavier. The tables give
  the requests per second of each load.
- A block with the step recorder also holds the recorder's files: `steps_gpu<N>.jsonl` (one line per engine step)
  and `finished_gpu<N>.jsonl` (one line per request). `step3_tail/ANALYSIS_SPEC.md` defines their fields. In
  `data/` they carry no process number, in their name or in their header, and the block's clock counts from the
  recorder's first clock value: the fields `mono` and `perf`, the times of the `a`, `g` and step lines, and
  `start_times` in the block's run files. The wall-clock times (`wall`, `ts`, `t0`, `t1`) are not shifted.
  The durations are rounded to the nanosecond, the step of the clocks they were read on, like the times of every
  other run file of `data/`: `ttfts`, `latencies`, `itls`, `server_queue_times`, `server_ttfts` and `duration` in
  the block's run files; `q`, `pf`, `dc` and `inf` in the `finished_gpu<N>.jsonl` files, where `tpot` is
  `dc / (ng - 1)` with the rounded `dc`.
  `data/` holds 456 MB in 247 files, 6 of them over 50 MB (the largest: 88 MB).
- Prices: the records of the four machines with a published cost (step 2's two and the winner's two) hold their
  price per second, the bill of the machine's Modal app divided by its container's duration.
- Names: each machine carries a public name in place of its run's own name; with the code, the name of the
  models' folder on the volume (`/models`) and the word `fingerprint` (the kind and the name of a level) were
  renamed.
- Processors: `cpu_fingerprint_s` is in the records of step 4's machines and of step 2's first machine
  (0.165 s). The records
  of step 2's second machine and of step 3's machine do not hold it; their values were
  0.294 s and
  0.289 s.

## The trace file

The tests of the launchers and any new measurement need the trace file, which is not in this repository. To rebuild
it from Azure's public file (run from the clone's root; put the CSV and the two files written, 169 MB and 111 MB,
in a folder outside the clone and give their paths):

```
# AzureLLMInferenceTrace_conv_1week.csv, from https://github.com/Azure/AzurePublicDataset (release dataset-llm-2024)
sha256sum AzureLLMInferenceTrace_conv_1week.csv   # a0cc9b969a9bbf0fd811802cbf4323edd3a209ace791e3799ad4f9207f213941
python3 -I -B trace/convert_azure_trace.py AzureLLMInferenceTrace_conv_1week.csv azure_conv_2024_median_hour
python3 -I -B trace/median_slice.py azure_conv_2024_median_hour.jsonl azure_conv_2024_from_median_chunk.jsonl
md5sum azure_conv_2024_from_median_chunk.jsonl    # 208a9e8372916e695a429ace5d131859
```

The trace file is the second file written, `azure_conv_2024_from_median_chunk.jsonl`. The test of the slice runs on
the first one:

```
python3 -I -B trace/test_median_slice.py azure_conv_2024_median_hour.jsonl <empty work folder>
```

The text sets (the prompts, as token ids) are made by `trace/fill_texts.py` from WildChat-1M and the model's
tokenizer: the program's first lines give its rules, the revisions of the dataset and of the tokenizer, the
packages and the command, and `trace/check_texts.py` checks the sets. The md5 of the `meta.json` of the sets used
here is in the settings files (`texts`, `meta`). They are needed for a new measurement only.

## The tests

Each step's page lists the tests of its programs. Those of the launchers need the modal package and aiohttp (run
here with modal 1.6.3 and aiohttp 3.14.5), and the work folders of all the tests together take several gigabytes.
The tests that need files this repository does not hold (the model's tokenizer, WildChat-1M, vLLM's source, a run
folder) are not listed in the pages.
