# Step 3. The slowest 1%: where the milliseconds go

One machine, step 2's setup, with a step recorder added to vLLM as plugins (`step3_tail/tail_plugins/`): for each
engine step it writes which requests the step held, how many prompt tokens it read, and when the step ran on the
GPU. The analysis follows the longest gap between two tokens of each of the slowest requests through these steps.
This machine has the slow kind of processor (see the README).

## Result

Each of the 1% slowest requests (by time per output token) has one longest gap between two of its tokens. At
4.8 requests/s, this gap falls on an engine step that also reads
another request's prompt for
37 of 40 of them. Such steps carry
1.4% of all the gaps of the run, and
72.3% of its gaps over 40 ms.

On the GPU, these steps last
14.6 times as long as steps that read no prompt and hold the same number of answers (median). The time
of a step grows with the prompt tokens it reads: a step that only writes for 1 to 4 answers takes
5.45 ms (median), one that also reads 2,049 to 4,096 prompt tokens
56.77 ms (table C).

Over this run the two GPUs are busy
86.9% and 85.0% of the time (in each recorder file, the sum of the steps' `busy`,
defined below, over the time from the run's first step to its last).

## Words

- **engine step**: one pass of vLLM's engine over the requests it holds; a step can write one token for each of
  several answers and read part of one or several prompts.
- **level**: a run (the files are named `level_<NN>_m<load>.json`).
- **the list**: the 1% slowest requests of the run, by time per output token for table A, by time to first token
  for table B.
- **gap**: the time between two tokens of an answer, as the client measured it (inter-token latency).
- **mixed step**: an engine step that also reads part of another request's prompt.
- **fwd, busy, idle**: a step's times on the GPU stream, from CUDA events: its forward pass and sampling (fwd), its
  whole time on the stream (busy), and the time the GPU waited for the CPU before it (idle).
- **no CUDA graph**: vLLM 0.34.0 captures CUDA graphs for steps of up to 8,192 tokens in all; a larger step runs
  without one.
- **engine CPU, the GPU not being the bottleneck**: the step was launched on an idle GPU; the time of such a step is
  not split between CPU and GPU, and the notes under each table give its forward time beside.

The docstring of `step3_tail/gap_tables.py` gives the full rule of tables A and B, and
[`step3_tail/ANALYSIS_SPEC.md`](../step3_tail/ANALYSIS_SPEC.md) the fields of the recorder's files.

## Tables

Written by `step3_tail/write_tables.py` from `data/step3/`.

Tables A and C carry the result above, and table B gives the time to the first token of the slowest requests; the
three come at two rates. Table D, for readers who profile, lists the GPU kernels that take the most time for each
step type (one copy run under NVIDIA Nsight Systems, nsys). Table E compares the runs with and without the step
recorder.

At 5.7 requests/s the notes under table A count
2,513 gaps over 40 ms and table E
2,514: table A sets apart one request, for which the client recorded fewer gaps than its
output tokens minus one, and one of its gaps is over 40 ms.

<!-- written by write_tables.py -->

Table A. Where the milliseconds go (measured): the longest gap between two tokens of each of the 1% slowest requests by time per output token, at 4.8 requests/s (40 requests, 20 of them over 40 ms per output token; one gap each; run with the step recorder)

| the gap's time spent in | total (ms) | share | median per gap (ms) | median per gap, every gap over 40 ms (ms) | median per gap, every gap (ms) |
|---|---|---|---|---|---|
| GPU stream: the step's forward pass and sampling (fwd) | 2,217.0 | 88.6% | 60.11 | 45.49 | 5.46 |
| GPU stream: the step's preparation before the forward (busy - fwd) | 2.4 | 0.1% | 0.00 | 0.00 | 0.07 |
| GPU idle, waiting for the CPU before the step (idle) | 0.0 | 0.0% | 0.00 | 0.00 | 0.00 |
| engine CPU, the GPU not being the bottleneck | 262.6 | 10.5% | 0.00 | 0.00 | 0.00 |
| engine steps without this request | 0.0 | 0.0% | 0.00 | 0.00 | 0.00 |
| after the engine: output processing, API server, stream, router, client | 21.1 | 0.8% | 0.36 | 0.88 | 0.00 |
| not attributed | 0.1 | 0.0% | 0.00 | 0.00 | 0.00 |
| the gap, as the client measured it | 2,503.2 | 100% | 62.10 | 47.83 | 5.66 |

Among the 1% slowest requests by time per output token, 37 of 40 had their longest gap between two tokens on a step that also read another request's prompt (against 1.4% of all gaps of the level, and 72.3% of its gaps over 40 ms); on the GPU, these steps lasted 14.6 times as long as steps without prompt reading that held the same number of answers (median).

In these steps: other requests' prompt tokens, median 4,196, at most 9,910; answers, median 2; steps over 8,192 tokens in all (no CUDA graph): 1 of 37.

Of the 2.4 ms of the row "busy - fwd": 2.4 ms in steps launched while the GPU was the bottleneck, 0.0 ms in steps launched on an empty GPU stream, 0.0 ms in other steps.

Intervals in the row "engine CPU" (their step did not wait for the GPU): 7; the fwd of these steps adds up to 155.8 ms and their busy to 156.7 ms, outside the sum: part of that row may have been GPU work. In 7 of them (262.6 ms), the next step also read another request's prompt. The call that launched that next step took 252.1 ms of these intervals (median 35.48 ms per interval).

Intervals in the row "engine CPU" over every gap over 40 ms of the level (1,955 gaps): 665 (part of that row may have been GPU work); in 665 of them (30,352.1 ms), the next step also read another request's prompt. The call that launched that next step took 29,323.9 ms of these intervals (median 40.93 ms per interval).

Requests of the level set apart from the columns "every gap over 40 ms" and "every gap" and from the two base rates of the sentence: 0 of 4,000.

One run of 4,000 requests in one container.

Table B. Where the milliseconds go (measured): the time to the first token of each of the 1% slowest requests by time to first token, at 4.8 requests/s (40 requests, 0 of them over 450 ms; run with the step recorder)

| the time to the first token spent in | total (ms) | share | median per request (ms) | median per request, every request over 450 ms (ms) | median per request, every request (ms) |
|---|---|---|---|---|---|
| on the way to the API server: client, router, network | 104.0 | 1.2% | 2.48 |  | 1.82 |
| API server and engine input | 55.9 | 0.6% | 1.35 |  | 1.03 |
| engine queue | 3,046.0 | 35.0% | 75.04 |  | 5.25 |
| GPU stream: the step's forward pass and sampling (fwd) | 5,152.7 | 59.2% | 129.17 |  | 0.00 |
| GPU stream: the step's preparation before the forward (busy - fwd) | 16.2 | 0.2% | 0.28 |  | 0.00 |
| GPU idle, waiting for the CPU before the step (idle) | 0.0 | 0.0% | 0.00 |  | 0.00 |
| engine CPU, the GPU not being the bottleneck | 166.2 | 1.9% | 0.00 |  | 27.02 |
| engine steps without this request | 0.0 | 0.0% | 0.00 |  | 0.00 |
| output processing of the first token's step | 6.4 | 0.1% | 0.15 |  | 0.11 |
| on the way back: API server, stream, router, client | 163.8 | 1.9% | 4.08 |  | 1.81 |
| not attributed | 0.0 | 0.0% | 0.00 |  | 0.00 |
| the time to the first token, as the client measured it | 8,711.2 | 100% | 205.89 |  | 71.40 |

The step that gives the first token also reads the request's own prompt.

Intervals in the row "engine CPU" (their step did not wait for the GPU): 1; the fwd of these steps adds up to 34.3 ms and their busy to 36.7 ms, outside the sum: part of that row may have been GPU work.

Intervals in the row "engine CPU" over every request of the level: 2,059; the fwd of these steps adds up to 67,381.1 ms and their busy to 69,092.9 ms, outside the sum: part of that row may have been GPU work.

Requests of the level without lines, absent from the columns "every request over 450 ms" and "every request": 0 of 4,000.

One run of 4,000 requests in one container.

Table C. The GPU time of the engine's steps by type (measured), at 4.8 requests/s (run with the step recorder)

| answers in the step | prompt tokens read in the step | GPU time, busy: median (ms) | GPU time, busy: p95 (ms) | GPU time, fwd: median (ms) | GPU time, fwd: p95 (ms) | steps |
|---|---|---|---|---|---|---|
| 1-4 | 0 | 5.45 | 6.35 | 5.37 | 6.26 | 219,575 |
| 1-4 | 1-512 | 31.62 | 36.15 | 31.46 | 33.81 | 566 |
| 1-4 | 513-1,024 | 31.65 | 36.13 | 31.49 | 33.71 | 855 |
| 1-4 | 1,025-2,048 | 38.45 | 45.12 | 38.26 | 43.83 | 396 |
| 1-4 | 2,049-4,096 | 56.77 | 72.29 | 56.35 | 71.93 | 700 |
| 1-4 | over 4,096, at most 8,192 tokens in all | 92.26 | 124.01 | 91.93 | 123.38 | 444 |
| 1-4 | over 8,192 tokens in all: no CUDA graph | 161.79 | 188.78 | 161.51 | 188.51 | 16 |
| 5-8 | 0 | 6.75 | 7.73 | 6.67 | 7.51 | 6,092 |
| 5-8 | 1-512 | 30.35 | 33.36 | 30.16 | 32.26 | 13 |
| 5-8 | 513-1,024 | 30.85 | 36.34 | 30.67 | 33.84 | 20 |
| 5-8 | 1,025-2,048 | 37.53 | 43.70 | 37.34 | 43.49 | 6 |
| 5-8 | 2,049-4,096 | 62.97 | 75.16 | 62.41 | 74.96 | 19 |
| 5-8 | over 4,096, at most 8,192 tokens in all | 96.58 | 135.71 | 96.30 | 133.70 | 14 |
| 5-8 | over 8,192 tokens in all: no CUDA graph | 186.97 | 186.97 | 183.81 | 183.81 | 1 |
| 9-16 | 0 | 9.13 | 9.27 | 9.04 | 9.18 | 4 |

One run of 4,000 requests in one container.

Table A. Where the milliseconds go (measured): the longest gap between two tokens of each of the 1% slowest requests by time per output token, at 5.7 requests/s (41 requests, 18 of them over 40 ms per output token; one gap each; run with the step recorder)

| the gap's time spent in | total (ms) | share | median per gap (ms) | median per gap, every gap over 40 ms (ms) | median per gap, every gap (ms) |
|---|---|---|---|---|---|
| GPU stream: the step's forward pass and sampling (fwd) | 2,325.7 | 89.1% | 61.19 | 45.51 | 5.79 |
| GPU stream: the step's preparation before the forward (busy - fwd) | 3.1 | 0.1% | 0.00 | 0.00 | 0.07 |
| GPU idle, waiting for the CPU before the step (idle) | 0.0 | 0.0% | 0.00 | 0.00 | 0.00 |
| engine CPU, the GPU not being the bottleneck | 261.8 | 10.0% | 0.00 | 0.00 | 0.00 |
| engine steps without this request | 0.0 | 0.0% | 0.00 | 0.00 | 0.00 |
| after the engine: output processing, API server, stream, router, client | 19.3 | 0.7% | 0.49 | 0.84 | 0.00 |
| not attributed | 0.2 | 0.0% | 0.00 | 0.00 | 0.00 |
| the gap, as the client measured it | 2,610.1 | 100% | 62.39 | 47.94 | 5.87 |

Among the 1% slowest requests by time per output token, 39 of 41 had their longest gap between two tokens on a step that also read another request's prompt (against 1.7% of all gaps of the level, and 72.4% of its gaps over 40 ms); on the GPU, these steps lasted 13.4 times as long as steps without prompt reading that held the same number of answers (median).

In these steps: other requests' prompt tokens, median 4,071, at most 7,937; answers, median 3; steps over 8,192 tokens in all (no CUDA graph): 0 of 39.

Of the 3.1 ms of the row "busy - fwd": 3.1 ms in steps launched while the GPU was the bottleneck, 0.0 ms in steps launched on an empty GPU stream, 0.0 ms in other steps.

Intervals in the row "engine CPU" (their step did not wait for the GPU): 7; the fwd of these steps adds up to 184.6 ms and their busy to 187.9 ms, outside the sum: part of that row may have been GPU work. In 7 of them (261.8 ms), the next step also read another request's prompt. The call that launched that next step took 251.6 ms of these intervals (median 35.72 ms per interval).

Intervals in the row "engine CPU" over every gap over 40 ms of the level (2,513 gaps): 898 (part of that row may have been GPU work); in 898 of them (41,253.3 ms), the next step also read another request's prompt. The call that launched that next step took 39,817.0 ms of these intervals (median 41.00 ms per interval).

Requests of the level set apart from the columns "every gap over 40 ms" and "every gap" and from the two base rates of the sentence: 1 of 4,005.

One run of 4,005 requests in one container.

Table B. Where the milliseconds go (measured): the time to the first token of each of the 1% slowest requests by time to first token, at 5.7 requests/s (41 requests, 0 of them over 450 ms; run with the step recorder)

| the time to the first token spent in | total (ms) | share | median per request (ms) | median per request, every request over 450 ms (ms) | median per request, every request (ms) |
|---|---|---|---|---|---|
| on the way to the API server: client, router, network | 123.0 | 1.3% | 2.88 |  | 1.91 |
| API server and engine input | 68.0 | 0.7% | 1.48 |  | 1.06 |
| engine queue | 3,390.6 | 36.9% | 86.66 |  | 6.13 |
| GPU stream: the step's forward pass and sampling (fwd) | 5,216.7 | 56.8% | 130.65 |  | 0.00 |
| GPU stream: the step's preparation before the forward (busy - fwd) | 16.7 | 0.2% | 0.28 |  | 0.00 |
| GPU idle, waiting for the CPU before the step (idle) | 0.0 | 0.0% | 0.00 |  | 0.00 |
| engine CPU, the GPU not being the bottleneck | 167.7 | 1.8% | 0.00 |  | 27.09 |
| engine steps without this request | 0.0 | 0.0% | 0.00 |  | 0.00 |
| output processing of the first token's step | 7.3 | 0.1% | 0.16 |  | 0.12 |
| on the way back: API server, stream, router, client | 200.8 | 2.2% | 4.59 |  | 2.04 |
| not attributed | 0.0 | 0.0% | 0.00 |  | 0.00 |
| the time to the first token, as the client measured it | 9,190.8 | 100% | 219.70 |  | 76.91 |

The step that gives the first token also reads the request's own prompt.

Intervals in the row "engine CPU" (their step did not wait for the GPU): 1; the fwd of these steps adds up to 111.3 ms and their busy to 111.5 ms, outside the sum: part of that row may have been GPU work.

Intervals in the row "engine CPU" over every request of the level: 2,051; the fwd of these steps adds up to 69,278.9 ms and their busy to 70,796.2 ms, outside the sum: part of that row may have been GPU work.

Requests of the level without lines, absent from the columns "every request over 450 ms" and "every request": 0 of 4,005.

One run of 4,005 requests in one container.

Table C. The GPU time of the engine's steps by type (measured), at 5.7 requests/s (run with the step recorder)

| answers in the step | prompt tokens read in the step | GPU time, busy: median (ms) | GPU time, busy: p95 (ms) | GPU time, fwd: median (ms) | GPU time, fwd: p95 (ms) | steps |
|---|---|---|---|---|---|---|
| 1-4 | 0 | 5.51 | 6.38 | 5.43 | 6.30 | 181,630 |
| 1-4 | 1-512 | 31.71 | 36.20 | 31.54 | 33.89 | 534 |
| 1-4 | 513-1,024 | 31.71 | 36.25 | 31.54 | 33.85 | 836 |
| 1-4 | 1,025-2,048 | 38.51 | 45.23 | 38.32 | 44.19 | 419 |
| 1-4 | 2,049-4,096 | 57.03 | 72.41 | 56.23 | 71.77 | 748 |
| 1-4 | over 4,096, at most 8,192 tokens in all | 92.58 | 126.15 | 92.15 | 124.17 | 455 |
| 1-4 | over 8,192 tokens in all: no CUDA graph | 158.03 | 192.41 | 157.76 | 192.13 | 14 |
| 5-8 | 0 | 6.76 | 7.76 | 6.68 | 7.61 | 10,866 |
| 5-8 | 1-512 | 30.31 | 36.26 | 30.13 | 33.76 | 43 |
| 5-8 | 513-1,024 | 30.43 | 36.31 | 30.25 | 33.81 | 45 |
| 5-8 | 1,025-2,048 | 38.47 | 45.20 | 38.29 | 43.01 | 24 |
| 5-8 | 2,049-4,096 | 61.87 | 73.49 | 61.62 | 72.16 | 43 |
| 5-8 | over 4,096, at most 8,192 tokens in all | 89.87 | 121.70 | 89.33 | 120.78 | 31 |
| 5-8 | over 8,192 tokens in all: no CUDA graph | 195.73 | 195.73 | 195.39 | 195.39 | 1 |
| 9-16 | 0 | 8.57 | 8.93 | 8.46 | 8.81 | 44 |
| 9-16 | 513-1,024 | 31.00 | 31.00 | 30.80 | 30.80 | 1 |

One run of 4,005 requests in one container.

Table D. The kernels that take the most time per step (median), by step type, at the load of the 5.7 requests/s run (the first 1,000 requests of the trace), copy 0 under nsys, a window of 3,000 steps

| step type | steps | kernel | median time per step (ms) | share of the step's GPU time |
|---|---|---|---|---|
| decode only | 2,927 | bmm_E2m1_E2m1E2m1_Fp32_Ab16_Bb16_Cb16_t128x8x512u2_s5_et128x8_m128x8x64_c1x1x1_rM_TN_transOut_schPd2x1x2x3_biasFp32M_relu2_bN_ldgsts_ldgstsSf_rgTma_clmp_dynB_sm100f | 0.858 | 7.9% |
| decode only | 2,927 | nvjet_sm100_qqtst_64x8_128x16_4x1_v_bz_TNT | 0.581 | 6.6% |
| decode only | 2,927 | nvjet_sm100_tst_128x8_64x12_2x1_v_bz_TNT | 0.483 | 7.1% |
| decode only | 2,927 | bmm_Bfloat16_E2m1E2m1_Fp32_Ab16_Bb16_t128x8x512u2_s5_et128x8_m128x8x64_c1x1x1_rM_TN_transOut_schPd2x1x2x3_biasFp32M_bN_rgTma_clmp_dynB_sm100f | 0.439 | 6.5% |
| decode only | 2,927 | nvjet_sm100_qqtst_128x8_128x12_2x1_v_bz_TNT | 0.409 | 6.0% |
| mixed, 1-512 prompt tokens read | 8 | fewer than 10 steps in the window | | |
| mixed, 513-1,024 prompt tokens read | 10 | bmm_E2m1_E2m1E2m1_Fp32_Ab16_Bb16_Cb16_t128x64x256_s5_et128x64_m128x64x64_c1x1x1_rM_TN_transOut_schPd2x1x2x3_biasFp32M_relu2_bN_tma_tmaSf_rgTma_clmp_dynB_sm100f | 6.023 | 25.4% |
| mixed, 513-1,024 prompt tokens read | 10 | bmm_Bfloat16_E2m1E2m1_Fp32_Ab16_Bb16tokFp32_t128x64x512_s4_et128x64_m256x64x64_c2x1x1_rM_TN_transOut_schPd2x1x2x3_biasFp32M_bN_rgTma_clmp_dynB_sm100f | 4.946 | 18.4% |
| mixed, 513-1,024 prompt tokens read | 10 | _chunk_scan_fwd_kernel | 1.002 | 4.6% |
| mixed, 513-1,024 prompt tokens read | 10 | nvjet_sm100_qqtst_128x160_128x8_2x1_2cta_v_bz_TNT | 0.936 | 3.6% |
| mixed, 513-1,024 prompt tokens read | 10 | nvjet_sm100_tst_128x160_64x8_2x1_2cta_v_bz_TNT | 0.874 | 3.0% |
| mixed, 1,025-2,048 prompt tokens read | 2 | fewer than 10 steps in the window | | |
| mixed, 2,049-4,096 prompt tokens read | 5 | fewer than 10 steps in the window | | |
| mixed, over 4,096 prompt tokens read, at most 8,192 tokens in all | 11 | bmm_E2m1_E2m1E2m1_Fp32_Ab16_Bb16_Cb16_t128x256x256_s4x4x4x4x1x4_et128x64_m256x256x64_c2x1x1_rM_TN_transOut_schPdx3_biasFp32M_relu2_eW8_fCp_tmOv_bN_tma_ldgSf_rgTma_clmp_lbW8_lsfbW4_dynB_sm100f | 14.948 | 17.3% |
| mixed, over 4,096 prompt tokens read, at most 8,192 tokens in all | 11 | cudnn_generated_fort_native_sm100_matMul_pointwise_pointwise_knob_0_128x256x128_1_0 | 11.719 | 14.2% |
| mixed, over 4,096 prompt tokens read, at most 8,192 tokens in all | 11 | nvjet_sm100_tst_128x256_64x6_2x1_2cta_v_bz_TNT | 8.677 | 10.3% |
| mixed, over 4,096 prompt tokens read, at most 8,192 tokens in all | 11 | bmm_Bfloat16_E2m1E2m1_Fp32_Ab16_Bb16_t128x256x256_s5x5x5x5x1x1_et128x64_m256x256x64_c2x1x1_rM_TN_transOut_schPdx3_biasFp32M_fCp_tmOv_bN_rgTma_clmp_dynB_sm100f | 8.193 | 9.4% |
| mixed, over 4,096 prompt tokens read, at most 8,192 tokens in all | 11 | _chunk_scan_fwd_kernel | 7.176 | 8.4% |
| mixed, over 8,192 tokens in all: no CUDA graph | 0 | fewer than 10 steps in the window | | |

The copy under nsys stops for 21.2 s at the end of the window; its run is not used to check the limits.

Table E. The runs with and without the step recorder, in one container (measured)

| requests/s | block | step recorder | requests over 40 ms per output token | over 450 ms to the first token | mean time per output token (ms) | mean time to first token (ms) | p99 per output token (ms) | p99 to the first token (ms) | gaps over 40 ms |
|---|---|---|---|---|---|---|---|---|---|
| 4.8 | 1 | yes | 20 | 0 | 7.00 | 76.9 | 27.9 | 188.4 | 1,955 |
| 4.8 | 2 | no | 17 | 0 | 6.96 | 75.5 | 27.2 | 196.5 | 1,800 |
| 5.7 | 1 | yes | 18 | 0 | 7.27 | 80.1 | 29.8 | 200.7 | 2,514 |
| 5.7 | 2 | no | 11 | 0 | 7.23 | 78.3 | 26.0 | 195.8 | 2,424 |

With the step recorder, at 4.8 requests/s: 20 requests over 40 ms per output token, against 17 without it in the same container; mean time per output token 7.00 ms, against 6.96 ms.

With the step recorder, at 5.7 requests/s: 18 requests over 40 ms per output token, against 11 without it in the same container; mean time per output token 7.27 ms, against 7.23 ms.

vLLM 0.34.0; vllm-router 0.1.17; trace 208a9e83; text sets meta 26f8be88.

## Rebuilding the tables

```
R=data/step3/step3_measure_machine1; T=<new work folder>; mkdir -p $T/tables $T/out
python3 -I -B step3_tail/gap_tables.py $R/block_00_* $T/tables
python3 -I -B step3_tail/ab_check.py $R $T/tables
cp data/step3/tables_given/kernel_table.json $T/tables/
python3 -I -B step3_tail/remedies_rule.py $T/tables/gap_tables_level_03_m9p42.json $T/tables/ab_check.json \
    $T/tables
python3 -I -B step3_tail/write_tables.py $R $T/tables $T/out
```

`$T/out/tables.md` is the text above. `write_tables.py` also writes a second file, an estimate of what the gaps
would have been without the other requests' prompts; this page gives the measured tables only.
`remedies_rule.py` applies a rule written before the run to table A at the published rate; its result, the first
chunk size for step 4 to try, goes to that second file.

## What is published

`data/step3/step3_measure_machine1/` holds the records the four programs read: the block with the step recorder
(the client's results with the gaps between tokens, the recorder's files), and the block without the recorder that
table E compares with it. Table D comes from a profile of one copy under NVIDIA Nsight Systems; the profile is not
published, and `data/step3/tables_given/kernel_table.json` holds the table's numbers as `kernel_table.py` wrote them,
its one duration rounded to the nanosecond.

## Running the tests

```
W=<new work folder, as an absolute path>; mkdir -p $W
for t in ab_check analyze_tail gap_tables kernel_table remedies_rule write_tables; do
    mkdir $W/$t; python3 -I -B step3_tail/test_$t.py $W/$t
done
```
