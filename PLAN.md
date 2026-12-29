# Plan, written on 2026-12-28 before the main run

The pilot used seed 900 only. It is excluded from every result. The main run uses seeds 1 to 5.

Task: reverse six digits, then add 3 to each (mod 10). One right answer per prompt, so the true
success probability p of every prompt is computed exactly. 1 prompt in 50 is held out; all scores are the
mean p over 500 held-out prompts.

Checkpoints: 5 base models taught the single operations and never the target, each then given
0, 4, 7, 10, 14, 20, 28 or 40 supervised updates on 300 worked examples = 40 checkpoints.

RL: GRPO, 400 steps, 32 new prompts a step, 16 attempts a prompt, Adam 1e-4, pass/fail reward, one run each.
Zero-update checkpoints also get, with the same budget: partial credit throughout; partial credit for 100
steps then pass/fail; hints (the first 1 to 5 digits supplied) on half the prompts.
Any checkpoint with 4+ updates that does not take off is rerun from the start with 1,600 steps.

Definitions
- observed zero: no success in 256 attempts on each of the 500 held-out prompts (128,000 attempts)
- improved: final p at least 0.01 above starting p
- took off: final p >= 0.5
- reliable: final p >= 0.85
- unchanged: every weight identical to the start

Predictions
1. Zero-update checkpoints under pass/fail RL: unchanged, 5 of 5.
2. Checkpoints with an observed success: most improve; not all become reliable.
3. Some observed-zero checkpoints have a true p above zero, and some of those may improve.
4. The expected number of groups containing a success, computed before RL, separates the runs that take off
   (Sanchez-Corcuera et al. 2611.26084 report even odds near 35 in their setting).
5. Partial credit gets the zero-update checkpoints off zero. Hints: no confident prediction (the pilot was flat).
6. Re-drawing the untouched model solves some prompts it failed 128 times.

Deviation: at about 16:53 the computer had a kernel panic (watchdog timeout) during the run, which was then four
parallel processes. The 16 runs already saved were kept. The rest use the same code and seeds in one low-priority process.

## Amendment, 2026-12-28 about 18:20, after seeing the first 55 runs (seeds 1 to 5, learning rate 1e-4)

26 of the 34 checkpoints with an observed success got worse, most to about zero after a handful of successes. diag.py on two
checkpoints (seed 5 with 28 updates, seed 1 with 20) traced this to the optimiser: Adam rescales a rare gradient to a
full-size step. At 1e-5, or when no-signal steps skip the optimiser, both checkpoints improve. The planned
1,600-step reruns at 1e-4 were stopped part way and are not used for any claim.

Second experiment, fixed before it runs: learning rate 1e-5, 800 steps, everything else the same, FRESH seeds 6 to 10,
40 pass/fail runs and 15 runs of the fixes on the zero-update models. Same definitions. It is the main result.
Paired check: all 40 original checkpoints for 150 steps at 1e-5, set against their first run at 1e-4 (step 140 of the log).
