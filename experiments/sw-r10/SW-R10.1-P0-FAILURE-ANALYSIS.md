# SW-R10.1 P0 Failure Analysis

**Question:** why did the CPU repeat of P0 pretraining (300 steps, seed 42, historical-CRLF corpus) stop after step 200,
with exit code 120 and an empty log?

**Short answer:** the evidence shows the process ended **without Python's normal exit path**. It rules out an uncaught Python
exception (disk, serialisation, data), and it rules out a corrupted checkpoint. It does **not** establish which external cause
ended the process. Out-of-memory termination is consistent with every observation but is not proven. The exit code 120 does not
prove OOM.

## Evidence

**1. Exit code 120 is not a diagnosis.**
Python returns 1 for an uncaught exception and 2 for usage errors. A process killed by a POSIX signal normally reports 128+n
(SIGKILL = 137, SIGSEGV = 139). 120 matches neither, so it most likely came from the sandbox process wrapper, not from the
trainer. Its meaning is unattributable from here.

**2. The empty log is explained by output buffering, and it proves the process did not exit cleanly.**
`foundation/training/trainer.py` writes progress with `print`. The process was started with stdout redirected to a file, so Python
block-buffers it (no `-u`). With `log_steps=10` the probe produced about 30 lines (≈2.4 KB) by step 300, below the 8 KB buffer. So
nothing reached disk unless the process exited through Python's normal shutdown. A hard kill loses the whole buffer. An uncaught
Python exception would have flushed stdout and written a traceback to stderr. The first probe attempt does exactly that: it wrote
a `Traceback` into this same log path. The second attempt wrote nothing.

**3. No Python exception, so no disk-full or serialisation exception was raised.**
Disk exhaustion in this code raises `RuntimeError: basic_ios::clear: iostream error` (reproduced in LM1 below). Serialisation errors
raise Python exceptions. Both would appear in the log through the same path as the first probe's traceback. Neither appears.

**4. No checkpoint was in mid-write.**
Saves write to a temporary file in the checkpoint directory and then rename it (`foundation/training/checkpoint.py`). The temporary
file is removed in a `finally`. After the death the checkpoint directory contained no `.tmp` file, so the process was not killed
inside `torch.save`. The two completed checkpoints are intact: `step-00000200.pt` and `best.pt` are valid zips (351 entries, no CRC
errors).

**5. Memory: consistent with OOM, not proven.**
The root cause of the memory peak is the optimiser state. For the 102M-parameter model in fp32: weights ≈ 410 MB, gradients ≈ 410 MB,
AdamW moments ≈ 820 MB, total ≈ 1.64 GB before the framework and activations. Measured in LM1 (same code, same data): RSS rises from
0.5 GB to ~3.2 GB in the first 20 seconds as the moments are allocated, then plateaus at 3.1–3.3 GB, with a peak high-water mark of
3.5 GB on a 3.9 GB host with no swap. The probe's own sample at about 12:52 read 2.9 GB RSS, and `free` showed 715 MB available.
So the probe was running within about 0.6 GB of the RAM ceiling. The probe survived the same plateau for 200 steps. OOM is therefore
plausible, especially if a transient spike occurred (for example at evaluation or a save), but nothing recorded proves it. The
kernel log tail showed no OOM lines, but I did not confirm that the full kernel log was readable.

**6. Disk: not the cause of this death.**
The root filesystem is 21 GB, about 18 GB used. The probe wrote three 1.2 GB files (step-100, step-200, best) before it died, and
free space fell to about 1.1 GB. A disk-full error during a save would have produced an exception (point 3). The LM1 run shows that
disk exhaustion is real and does not look like the probe's death.

**7. Sandbox events: not correlated.**
The kernel logged VM-fork events at uptime 4147 s (12:15 UTC), 5682 s (12:41 UTC) and 7076 s (13:04 UTC). The probe started at
12:39 and kept writing after the 12:41 event, so that event did not kill it. The probe had been observed as exited by 13:01 UTC,
before the 13:04 event.

## Verdict
| Hypothesis | Verdict |
|---|---|
| Uncaught Python exception (any cause) | **Excluded** by points 2–3 |
| Serialisation or checkpoint corruption | **Excluded** by point 4 and the intact checkpoints |
| Disk exhaustion | **Excluded for this death** by point 3 (would have raised a logged exception); **demonstrated as a real hazard** by LM1 |
| Hard termination without Python cleanup (OOM kill or external kill) | **Consistent with all evidence. Most likely class.** |
| OOM specifically | Plausible, not proven. Peak RSS of about 3.3 GB against 3.9 GB of RAM makes it credible |
| Sandbox-induced termination | Not correlated in time; unproven |

## Related finding from the bounded run (LM1)
The LM1 run (`experiments/sw-r10/lm1/`) completed 30 steps (loss 9.90 → 6.16), then failed in the **final save**. Because
`max_steps` (30) is a multiple of `save_steps` (30), the trainer writes the same step twice: `step-00000030.pt` and `final.pt`.
The disk had 2.27 GB free at the start of that run, and the two writes need about 2.4 GB. The minimum free space logged was 26 MB, and the
run ended with `RuntimeError: basic_ios::clear: iostream error`. The step-30 checkpoint written first is intact. This confirms
the disk hazard and the duplicate-write behaviour.

## Corrective actions (none applied to historical runs)
1. Run training with unbuffered output (`python -u`, or flush each line) and write logs to a file, so a death leaves evidence.
2. Record peak RSS and free disk while training (implemented in `scripts/sw10_1_bounded_run.py`).
3. Avoid the duplicate final write when `max_steps` is a multiple of `save_steps`. This changes disk use only, not numerics, but it is a code change, so it must get a new experiment identity.
4. Keep at least 2× checkpoint size free before a run (about 2.5 GB for this model).
5. Make the wrapper record the signal or cause of termination.
6. A repeat of P0 can only be called reproduced when it reaches step 300 and matches the recorded eval loss (5.113317) within 1e-4.
