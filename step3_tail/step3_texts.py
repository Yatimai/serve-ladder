"""serve-ladder step3_tail: the published texts of step 3, in one place: the titles, headers and row names of tables
A to E, the sentences under them, the sentence that puts the runs with and without the step recorder side by side,
the sentence of each case of the rule that chooses the next step size, and the lines of provenance. The programs
that write (write_tables.py, remedies_rule.py) take every text from here and only fill the numbers in braces; they
never rephrase one. The texts of the second group, under PROPOSED, are the ones written with these programs.
"""

# ------------------------------------------------------------------------------------------------------------ table A
A_TITLE = ("Where the milliseconds go (measured): the longest gap between two tokens of each of the 1% slowest "
           "requests by time per output token, at {rps} requests/s ({m} requests, {n40} of them over 40 ms per output "
           "token; one gap each; run with the step recorder)")
A_HEAD = ("| the gap's time spent in | total (ms) | share | median per gap (ms) | median per gap, every gap over 40 ms "
          "(ms) | median per gap, every gap (ms) |")
A_ROWS = (("fwd", "GPU stream: the step's forward pass and sampling (fwd)"),
          ("prep", "GPU stream: the step's preparation before the forward (busy - fwd)"),
          ("idle", "GPU idle, waiting for the CPU before the step (idle)"),
          ("cpu", "engine CPU, the GPU not being the bottleneck"),
          ("without", "engine steps without this request"),
          ("after", "after the engine: output processing, API server, stream, router, client"),
          ("not_attributed", "not attributed"),
          ("gap", "the gap, as the client measured it"))
SENTENCE = ("Among the 1% slowest requests by time per output token, {a} of {m} had their longest gap between two "
            "tokens on a step that also read another request's prompt (against {b}% of all gaps of the level, and "
            "{c}% of its gaps over 40 ms); on the GPU, these steps lasted {x} times as long as steps without prompt "
            "reading that held the same number of answers (median).")
SENTENCE_LINE = ("In these steps: other requests' prompt tokens, median {p}, at most {q}; answers, median {r}; steps "
                 "over 8,192 tokens in all (no CUDA graph): {s} of {a}.")
SCOPE = "One run of {requests} requests in one container."

# ------------------------------------------------------------------------------------------------------------ table B
B_TITLE = ("Where the milliseconds go (measured): the time to the first token of each of the 1% slowest requests by "
           "time to first token, at {rps} requests/s ({m} requests, {n450} of them over 450 ms; run with the step "
           "recorder)")
B_HEAD = ("| the time to the first token spent in | total (ms) | share | median per request (ms) | median per "
          "request, every request over 450 ms (ms) | median per request, every request (ms) |")
B_ROWS = (("to_api", "on the way to the API server: client, router, network"),
          ("api", "API server and engine input"),
          ("queue", "engine queue"),
          ("fwd", "GPU stream: the step's forward pass and sampling (fwd)"),
          ("prep", "GPU stream: the step's preparation before the forward (busy - fwd)"),
          ("idle", "GPU idle, waiting for the CPU before the step (idle)"),
          ("cpu", "engine CPU, the GPU not being the bottleneck"),
          ("without", "engine steps without this request"),
          ("output", "output processing of the first token's step"),
          ("back", "on the way back: API server, stream, router, client"),
          ("not_attributed", "not attributed"),
          ("ttft", "the time to the first token, as the client measured it"))
B_UNDER = "The step that gives the first token also reads the request's own prompt."

# ------------------------------------------------------------------------------------------------------------ table C
C_HEAD = ("| answers in the step | prompt tokens read in the step | GPU time, busy: median (ms) | GPU time, busy: p95 "
          "(ms) | GPU time, fwd: median (ms) | GPU time, fwd: p95 (ms) | steps |")
C_ANSWERS = ("1-4", "5-8", "9-16", "17-32", "over 32")
C_PROMPT_TOKENS = ("0", "1-512", "513-1,024", "1,025-2,048", "2,049-4,096", "over 4,096, at most 8,192 tokens in all",
                   "over 8,192 tokens in all: no CUDA graph")

# ------------------------------------------------------------------------------------------------------------ table D
D_TITLE = ("The kernels that take the most time per step (median), by step type, at the load of the 5.7 requests/s "
           "run (the first {requests} requests of the trace), copy 0 under nsys, a window of {n} steps")
D_MARK = "copy under nsys"  # the mark of the block under nsys: the title of table D carries its words
D_HEAD = "| step type | steps | kernel | median time per step (ms) | share of the step's GPU time |"
D_FEWER = "fewer than 10 steps in the window"
NSYS_LIMIT = ("The copy under nsys stops for {stop_s} s at the end of the window; its run is not used to check the "
              "limits.")

# ------------------------------------------------------------------------------------------------------------ table E
E_HEAD = ("| requests/s | block | step recorder | requests over 40 ms per output token | over 450 ms to the first "
          "token | mean time per output token (ms) | mean time to first token (ms) | p99 per output token (ms) | p99 "
          "to the first token (ms) | gaps over 40 ms |")
AB = ("With the step recorder, at {rps} requests/s: {k} requests over 40 ms per output token, against {k1} without it "
      "in the same container; mean time per output token {t} ms, against {t1} ms.")

# --------------------------------------------------------------------------- the rule that chooses the next step size
REMEDY_CASE_1 = ("Among the 1% slowest requests by time per output token, the longest gaps between two tokens mostly "
                 "fell on steps that also read another request's prompt, and most of their time was spent in those "
                 "steps, on the GPU.")
REMEDY_CASE_2 = ("Among the 1% slowest requests by time per output token, most of the longest gaps between two tokens "
                 "fell on steps that read no other request's prompt; the largest part of their time was: {row}.")
REMEDY_CASE_3 = ("Among the 1% slowest requests by time per output token, most of the time of the longest gaps "
                 "between two tokens was spent outside the step (engine CPU, after the engine, engine steps without "
                 "this request); the largest part of it was: {row}.")
REMEDY_OTHER = ("Among the 1% slowest requests by time per output token, the largest part of the time of the longest "
                "gaps between two tokens was: {row}.")

# --------------------------------------------------------------------------------------------------------- provenance
MACHINES = "Machines: machine 1 {run_id} (${price} per second, rounded to 7 decimals)."
VERSIONS = "vLLM {vllm}; vllm-router {router}; trace {trace}; text sets meta {texts}."

# ------------------------------------------------------- PROPOSED: written with the programs
PROPOSED = {
    "TABLE_LABEL": "Table {letter}.",
    "C_TITLE": ("The GPU time of the engine's steps by type (measured), at {rps} requests/s (run with the step "
                "recorder)"),
    "E_TITLE": "The runs with and without the step recorder, in one container (measured)",
    "E_YES": "yes",
    "E_NO": "no",
    "D_DECODE_ONLY": "decode only",
    "D_MIXED": "mixed, {bucket} prompt tokens read",
    "D_MIXED_OVER": "mixed, over 4,096 prompt tokens read, at most 8,192 tokens in all",
    "D_MIXED_NO_GRAPH": "mixed, {bucket}",
    "A_PREP_STATES": ("Of the {total} ms of the row \"busy - fwd\": {bottleneck} ms in steps launched while the GPU "
                      "was the bottleneck, {empty} ms in steps launched on an empty GPU stream, {other} ms in other "
                      "steps."),
    "CPU_NOTE": ("Intervals in the row \"engine CPU\" (their step did not wait for the GPU): {n}; the fwd of these "
                 "steps adds up to {fwd} ms and their busy to {busy} ms, outside the sum: part of that row may have "
                 "been GPU work."),
    "A_CPU_NEXT": "In {k} of them ({ms} ms), the next step also read another request's prompt.",
    "A_CPU_LAUNCH": ("The call that launched that next step took {launch} ms of these intervals (median {median} ms "
                     "per interval)."),
    "A_CPU_LEVEL": ("Intervals in the row \"engine CPU\" over every gap over 40 ms of the level ({n40} gaps): {n} "
                    "(part of that row may have been GPU work); in {k} of them ({ms} ms), the next step also read "
                    "another request's prompt."),
    "A_LEVEL_APART": ("Requests of the level set apart from the columns \"every gap over 40 ms\" and \"every gap\" and "
                      "from the two base rates of the sentence: {n} of {requests}."),
    "A_SET_APART": "Set apart from the table: {n} of the {m} requests ({reasons}).",
    "APART_REASON": "{reason}: {n}",
    "APART_REASONS": {
        "not joined to its steps": "not joined to its steps",
        "preempted by the engine": "preempted by the engine",
        "its number of gaps is not its number of output tokens minus one":
            "its number of gaps is not its number of output tokens minus one",
        "its steps after the prompt reading are not as many as its output tokens":
            "its steps after the prompt reading are not as many as its output tokens",
        "a step or a time of a gap is missing": "a step or a time of a gap is missing",
    },
    "NO_SENTENCE_APART": "requests of the list set apart from the table: {n} of {m}",
    "B_SET_APART": "Set apart from the table: {n} of the {m} requests (no lines).",
    "B_LEVEL_APART": ("Requests of the level without lines, absent from the columns \"every request over 450 ms\" and "
                      "\"every request\": {n} of {requests}."),
    "B_CPU_LEVEL": ("Intervals in the row \"engine CPU\" over every request of the level: {n}; the fwd of these steps "
                    "adds up to {fwd} ms and their busy to {busy} ms, outside the sum: part of that row may have "
                    "been GPU work."),
    "B_BACK_NEGATIVE": ("Requests of the level with a negative way back (clocks): {n}; it is in \"not attributed\", "
                        "with its sign."),
    "NO_TABLE": "No table: {reason}.",
    "NO_SENTENCE": "No sentence: {reason}.",
    "NO_AB_SENTENCE": "No sentence at {rps} requests/s: {reason}.",
    "AB_NOT_READ": "the level with the step recorder and the level without it are not both read at this load",
    "NO_X": "no step that also read another request's prompt has both its GPU time and a reference",
    "NO_TABLE_D": "No table: the run under nsys was not read ({reason}).",
    "NSYS_MISSING": "it did not run, or its report could not be read",
    "REMEDY_CPU_NOTE": ("Intervals in the row \"engine CPU\" of these gaps (their step did not wait for the GPU): {n}; "
                        "in {k} of them ({ms} ms), the next step also read another request's prompt; the call that "
                        "launched that next step took {launch} ms of these intervals."),
}
