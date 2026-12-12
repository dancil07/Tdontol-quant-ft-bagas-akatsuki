"""Sourced constants. Every value names its origin in the comment directly above it."""

# Exit reserve: the log of a public tournament run prints "deadline in 3540s" for a 1.0 hour task, i.e. 3600 s
# minus 60 s.
EXIT_RESERVE_SECONDS = 60.0

# Completion marker file name: G.O.D/core/constants/quant.py:36
MANIFEST_NAME = "quant_manifest.json"

# Maximum files the manifest may list: G.O.D/core/constants/quant.py:37
MANIFEST_MAX_FILES = 2048

# Upload cap = multiplier x the base model's bf16 bytes: G.O.D/core/constants/quant.py:39
ARTIFACT_MAX_BYTES_MULTIPLIER = 1.25

# Suffixes the trainer refuses in the artifact: G.O.D/trainer/constants.py:211-227
FORBIDDEN_SUFFIXES = (
    ".py", ".pyc", ".pyo", ".pyw", ".so", ".sh", ".bash", ".exe",
    ".dll", ".dylib", ".wasm", ".js", ".jar", ".class", ".dockerfile",
)

# Half of DECODE_TIMEOUT_SECONDS = 900 (G.O.D/core/constants/quant.py:14): the decoder limits itself to half the sandbox timeout.
DECODE_SELF_LIMIT_SECONDS = 450.0

# Chunk size of the validator's scan of decoded files: G.O.D/trainer/quant_decode/output_check.py:26 (64 MiB).
LOSSLESS_CHUNK_BYTES = 64 * 1024 * 1024

# paper ZipNN arXiv 2411.05239: generic compressors give ~70-78% on BF16 and higher levels add little; our lab log
# of BF16 weight chunks shows zstd level 1 is >2x faster and slightly smaller than level 3 on normal-distributed weights.
ZSTD_LEVEL = 1

# Measured in our lab log of the target models' files: the decoded shards of a target are about 1.16 GB each.
SHARD_MAX_BYTES = 1 << 30

# 12 evenly spaced values from 1.0 down to 0.45. Measured in our lab log of published quantised models: the median
# scale relative to the min-max scale is 0.54 to 0.71 for every miner.
FLOOR_CLIP_GRID = tuple(round(1.0 - 0.05 * i, 2) for i in range(12))

# Quantisation budget of the fixed floor: half of our 120 s goal for publishing the floor, the other half for the
# write, the self-check and the publication. Measured in our lab runs: a 7B model (6.5B linear weights, 17 CPUs)
# took 172.6 s to publish the floor with all 12 ratios (log of the run; 181.2 s in an earlier run); the grid
# shrinks to fit this budget.
FLOOR_QUANTISE_SECONDS = 60.0

# A published champion entry's code relaunches its worker at most twice (our lab log of a study of that published
# code); we allow the same number of relaunches.
MAX_RELAUNCHES = 2

# Relaunch only if the remaining time is at least this multiple of the measured floor time. The floor is
# published within the first minutes of public tournament log lines; the multiple is our own choice. A published
# champion entry's code also relaunches only with enough time left (more than 600 s; our lab log of a study of
# that published code).
RELAUNCH_FLOOR_MULTIPLE = 3.0

# Wait for the publication lock: a public tournament log line "exported block-ap result (8s)" is the largest export
# seen, 8 seconds.
LOCK_WAIT_SECONDS = 20.0

# Magic bytes of our own container format (QTF1): our own design, no external log or paper behind it.
CONTAINER_MAGIC = b"QTF1"

# Bounds the float32 temporaries of the floor quantiser to about 100 MB per chunk; the decoder sandbox floor of 8 GiB in
# G.O.D/trainer/constants.py:88 is the smallest memory limit this code runs under.
FLOOR_CHUNK_ELEMENTS = 1 << 22

# Number of interleaved rANS lanes: measured in our codec spike log (speed table: 1024 lanes give 46.6 M symbols/s encode, 21.6 M decode).
RANS_LANES = 1024

# Probability precision of the rANS frequencies (they sum to 2**16): paper arXiv 1402.3392 section 5.
RANS_PROB_BITS = 16

# Number of row classes (0 = all-zero row, 1..31): measured in our lab log of target models, row classes run 1 to 31.
ROW_CLASS_COUNT = 32

# Number of column classes (0 = all-zero column, 1..15): measured in our lab log of target models, column classes are mostly 5 to 11.
COL_CLASS_COUNT = 16

# Class steps per octave of the row or column magnitude: the policy measured in our lab log of the codec spike.
CLASS_STEPS_PER_OCTAVE = 2

# Class offset of a magnitude of 1.0 on the row axis: the policy measured in our lab log of the codec spike.
ROW_CLASS_BIAS = 16

# Class offset of a magnitude of 1.0 on the column axis: the policy measured in our lab log of the codec spike.
COL_CLASS_BIAS = 8

# Smallest symbol count of a context: our lab log of the codec spike: the smallest overhead of the four values tried.
MIN_CONTEXT_SYMBOLS = 1024

# Half width of the level alphabet of a table: measured in our lab log of target models, dominant levels -4 to 4, tail to about 200.
TABLE_HALF_WIDTH = 255

# zstd level of the side information: a published champion entry's code uses level 19 for its headers (our lab log of a study of that
# published code); side info stays under 1% of the file (measured in our lab log of the codec spike).
SIDEINFO_ZSTD_LEVEL = 19

# Number of decoded segments the writer aims for: G.O.D/core/constants/quant.py:15, the sandbox decoder has 16 CPUs.
SEGMENT_TARGET_COUNT = 16

# Smallest segment of decoded bytes: our lab log of the codec spike: the lane states cost 8 bytes per lane per
# segment, which must stay under 0.05% of a stream of about 16 MB.
SEGMENT_MIN_BYTES = 128 * 1024 * 1024

# Symbols per coded chunk: the sandbox memory limit in G.O.D/trainer/constants.py:88, one chunk uses about 100 MB in the decoder.
CODED_CHUNK_SYMBOLS = 1 << 22

# CPUs of the validator's decode sandbox: G.O.D/core/constants/quant.py:15 DECODE_CPUS.
DECODE_SANDBOX_CPUS = 16

# Evaluator cap on the length of one eval example: G.O.D/validator/tasks/prep/constants.py:56
EVAL_MAX_SEQUENCE_LEN = 4096

# Length of one packed training sequence: log `block-ap: 4866 distinct 1024-token sequences in the train split`
SEQUENCE_TOKENS = 1024

# Rows of the train split that are tokenised: log `qc.data: train split: 6000 rows tokenised (instruct) from 28607`
TRAIN_SUBSET_ROWS = 6000

# Floor of the risk margin added to the loss ratio. Log `gptq alpha=9.86e-07: r=1.03895 se=0.00251 T=1.00 bytes=400.5MB S=404.4MB`
# only fits priced = r + max(0.003, se); observed in the public tournament log lines.
PRICE_MARGIN_MIN = 0.003

# Standard errors added to the ratio in the normal regime: same log line as PRICE_MARGIN_MIN, where the margin
# is 1 x se (observed in public tournament logs).
PRICE_Z_NORMAL = 1.0

# Standard errors added to the ratio in the template regime: the logs of a template-regime run
# (public tournament log lines) fit r + 2 x se.
PRICE_Z_TEMPLATE = 2.0

# Standard errors added to the ratio in the memorised regime: 1, matching the normal regime so freeform pricing
# tracks each task's knee and measured standard error without double-penalising memorised tasks; public tournament
# log lines price memorised freeform runs with r + max(0.003, se). Our lab log of 11 memorised runs had r_test - r_cal
# mean +0.0058 and sd 0.0044, so z = 1 trades a modest overshoot risk for tighter effective bytes across general tasks.
PRICE_Z_MEMORISED = 1.0

# Memorisation thresholds on the loss ratio of the train rows against the calibration rows / the reference loss:
# log `regime probe: ... (auto, thresholds 0.9 / test 0.72)`
# the test reference is QUANT_TARGET.reference_loss: a public tournament log prints 0.676 = 1.21034 / 1.79017
REGIME_RHO_CAL = 0.9
REGIME_RHO_TEST = 0.72

# Train rows scored by the regime probe: log `regime probe: bf16 loss on 512 train rows`
REGIME_PROBE_ROWS = 512

# A token type seen fewer times than this is rare: log `24370 seen under 5 times`
RARE_TYPE_COUNT = 5

# New-type rate below which the vocabulary counts as closed: log `closed under 1e-05`
CLOSED_VOCABULARY_RATE = 1e-5

# Share of spans that must agree on a token for it to be template: our own choice. The target log only prints
# `template probe: X 88.0 nats/row over 226 calibration rows`.
TEMPLATE_AGREEMENT = 0.95

# Longest template prefix or suffix, in tokens: our own choice, same origin as TEMPLATE_AGREEMENT
# (log `template probe: X 88.0 nats/row over 226 calibration rows`).
TEMPLATE_MAX_TOKENS = 16

# Smallest gain (1 - r_without) that makes a task a template task: our own choice, same origin as
# TEMPLATE_AGREEMENT; it is an inference from the public tournament log lines.
TEMPLATE_MIN_GAIN = 0.05

# Standard errors the gain must exceed: our own choice, same origin as TEMPLATE_MIN_GAIN
# (an inference from the public tournament log lines).
TEMPLATE_GAIN_SE = 3.0

# Top-k of the teacher distribution that is kept for distillation: log `e2e teacher reuse: 576 of 1286 steps from kept teacher top-64`
TEACHER_TOP_K = 64

# Share of the free GPU memory the scoring batches may use for logits: our own choice. The GPU sizes come from
# G.O.D/validator/tournament/gpu_requirements.py (one H100 up to 4B parameters).
SCORING_MEMORY_FRACTION = 0.25

# Bytes held per logit while scoring: our own choice, one bf16 logits tensor (2 bytes) plus the float32 copy of the
# selected rows (4 bytes); GPU sizes from G.O.D/validator/tournament/gpu_requirements.py.
SCORING_BYTES_PER_LOGIT = 6

# Smallest scale the fixed quantiser uses and the fallback scale of a degenerate group: the pack-quantized checkpoint format
# requires a positive, finite BF16 scale (our lab log of the format). 2**-30 is exactly representable in BF16 and its square does not underflow in
# float32 (the gradient of w / s divides by s squared, and 0 x inf would become NaN).
SCALE_FLOOR = 2.0 ** -30

# Activation memory block-AP may hold per GPU, in bytes: log `block-ap: activation budget 40.0 GB per GPU (70.1 GB free)`
BLOCKAP_ACTIVATION_BYTES = 40 * 2**30

# Share of the free device memory the activations may take on a smaller device: log `block-ap: activation budget 40.0 GB
# per GPU (70.1 GB free)` is 40.0 of 70.1 GB free; the budget follows this fraction on a smaller GPU.
BLOCKAP_ACTIVATION_FRACTION = 0.6

# Rows of a block-AP training step: log `block-ap data parallel: ..., 4 + 4 rows a step`
BLOCKAP_ROWS_PER_STEP = 4

# Learning rate of scales and zero points in block-AP: paper EfficientQAT arXiv 2407.11062 section 4.1
BLOCKAP_LR_QUANT = 1e-4

# Learning rate of the weights in block-AP, 2-bit and 3/4-bit: paper EfficientQAT arXiv 2407.11062 section 4.1 (2e-5 for
# 2 bits, 1e-5 for 3 and 4 bits)
BLOCKAP_LR_WEIGHT_2BIT = 2e-5
BLOCKAP_LR_WEIGHT = 1e-5

# Share of the sequences held out to measure a block's mse: our own choice; the target log line
# `ff block-ap layer 1/16: held mse ...` reports a held-out row set (log lines of public tournament runs).
BLOCKAP_HELD_FRACTION = 0.05

# Largest relative error of replaying blocks against the model's own forward: our own choice; the replay runs the same
# operations, so only rounding differs. paper GPTQ arXiv 2210.17323 processes a model block by block the same way.
BLOCK_REPLAY_TOLERANCE = 1e-3

# Largest relative mean squared difference between a block's bfloat16-autocast forward and its float32 forward for
# mixed-precision block training to be used: paper EfficientQAT arXiv 2407.11062 (its block_ap.py trains under autocast
# with float32 parameters); log `1488 steps, 18s` (target, a block of the same size) against log `150.8 ms a step` (our
# float32 run, our lab log). The threshold itself is our own choice: bf16 keeps 8 bits of mantissa and a
# healthy block differs by about 1e-4.
BLOCK_AMP_MAX_REL_MSE = 1e-2

# Which liger-kernel patches the step window installs (rope, rms_norm, swiglu; never the loss kernels): all three, as the
# kill test measured (RESCOPE-1 5.2): the share of the held mse that the window forward differs by was at most 0.0036 for every
# component and for the three together, in all four cells. Never the loss kernels. Changed here and nowhere else.
# source: log `liger_scan_s0.json` (bench/results/liger_scan, liger-kernel 0.8.2, 7 Dec 2026), spike REPORT.md Q2
LIGER_ROPE = True
LIGER_RMS_NORM = True
LIGER_SWIGLU = True

# Largest share of a block's held mse that the step window's forward may differ from the original forward by (gap gate, per
# train_block call): at 0.005 the excess error left in the original forward is at most 1 % of the final held mse while the
# block improves by at least half. RESCOPE-1 5.1b (an inferred least-squares bound), log `liger_scan_s0.json`: 0.0021 to 0.0036.
LIGER_MAX_GAP = 0.005

# Share of the time budget block-AP may use: log `block-ap` took 1214 of 3532 seconds, 1319 of 3531 and 2119 of 5334
# (public tournament logs)
BLOCKAP_TIME_SHARE = 0.38

# Most and fewest steps of one block: log `block-ap layer 1/26: ... 1500 steps` is the most; the fewest is our own choice
BLOCKAP_MAX_STEPS = 1500
BLOCKAP_MIN_STEPS = 100

# Multipliers of the base learning rates that the probe tries: our own choice; it replaces the target's
# `lr x1.00` (log line, derived from the weight range) with a measured pick
BLOCKAP_LR_GRID = (0.5, 1.0, 2.0)

# Steps of one learning-rate probe: our own choice, so that the three probes cost under one percent of the time of one
# block at 1500 steps (log `block-ap layer 1/26: ... 1500 steps`)
BLOCKAP_LR_PROBE_STEPS = 60

# Least seconds the exit needs, and the factor on the measured floor export time: the largest export seen took 8 s,
# log `exported block-ap result (8s)`
EXPORT_RESERVE_MIN_SECONDS = 5.0
EXPORT_RESERVE_FACTOR = 2.0

# Sequences used for the Fisher statistics: log `true Fisher (sampled labels, per token) over 48 sequences`
FISHER_SEQUENCES = 48

# Calibration sequences for the input Hessians: paper GPTQ arXiv 2210.17323: 128 calibration segments
HESSIAN_SEQUENCES = 128

# A column is dead when its Hessian diagonal is at most this share of the median: paper WaterSIC arXiv 2603.04956
# section 4: dead feature `[Sigma_X]_ii < tau x median`, `tau = 1e-3`
DEAD_FEATURE_RATIO = 1e-3

# Hessian damping, as a share of the mean live diagonal: paper WaterSIC arXiv 2603.04956: damping `1e-4` is enough
# once dead features are removed
HESSIAN_DAMPING = 1e-4

# Column-step exponent: log `alternative allocation {'col_power': 0.15}` and `{'col_power': 0.35}`; the default sits
# between them (inference)
ALLOC_COL_POWER = 0.25

# Column-step exponents tried as alternatives: log `alternative allocation {'col_power': 0.15}` and `{'col_power': 0.35}`
ALLOC_COL_POWER_ALTERNATIVES = (0.15, 0.35)

# Row-sensitivity smoothing: log `alternative allocation {'smooth': 0.1}` and `{'smooth': 0.01}`; the default sits
# between them, geometric mean 0.032 (inference)
ALLOC_SMOOTH = 0.03

# Smoothing values tried as alternatives: log `alternative allocation {'smooth': 0.1}` and `{'smooth': 0.01}`
ALLOC_SMOOTH_ALTERNATIVES = (0.1, 0.01)

# Row step ceiling relative to the row RMS: log `linear rows at the ceiling (kmax 3)`
ROW_STEP_KMAX = 3.0

# Expected excess of the first evaluation over 1: log `gptq alpha=3.371e-07: r=1.00658`, the first evaluation
# targets 0.0044 to 0.0066 above 1
FIRST_EXCESS = 0.005

# Allowed range of the per-column LMMSE gain: our own choice, a gain outside it means the column is nearly empty;
# paper WaterSIC arXiv 2603.04956 uses the LMMSE correction without a bound
LMMSE_GAIN_RANGE = (0.5, 2.0)

# Step cap, relative to the row RMS, for embedding rows held by the train rows or special tokens: log `rows of a tied
# matrix held by the task's train rows or special tokens (110 more by calibration rows alone): steps at most 0.7 of their RMS`
EMBED_HELD_CAP = 0.7

# Step, relative to the row RMS, for tied rows never seen whose token text is foreign to the train text:
# log `never seen, their token text foreign to the train text: step 6 of their RMS`
EMBED_FOREIGN_STEP = 6.0

# Caps tried for the foreign rows instead of the forced step, ROW_STEP_KMAX down to EMBED_HELD_CAP: ours (RUN-R25);
# log `17112 of 128256 rows ... step 6 of their RMS` on Llama (r 1.0066), no forced rows on gemma2 (our lab log)
EMBED_FOREIGN_CAP_STEPS = 4

# New-type rate under which unseen input rows are zeroed: log shows unseen rows zeroed at new-type rate 0.000277 and
# not at 0.00352; the threshold is an inference (public tournament logs)
EMBED_ZERO_RATE = 1e-3

# Share of the letters of seen tokens that the task scripts must cover: our own choice, the log only says
# `token text foreign to the train text` (public tournament logs)
SCRIPT_COVERAGE = 0.999

# Default slope of the loss ratio per unit of c in the target ratio: log `target`: the goal of every gptq evaluation is `r = 1.038 = 1.04 - 0.003 + 5 / (2 x 2500)`
SEARCH_DEFAULT_SLOPE = 5.0

# Largest factor by which c moves between evaluations: the target log shows the largest jump seen, 2.94 times (`3.557e-07` to `1.047e-06`)
SEARCH_MAX_FACTOR = 3.0

# Evaluations per allocation: the target log shows three evaluations per allocation
SEARCH_EVALUATIONS = 3

# Most evaluations per allocation: our own choice for a first evaluation farther away than the target's; the log shows at most four (public tournament logs)
SEARCH_MAX_EVALUATIONS = 6

# Most evaluations of an alternative allocation: a public tournament log line: every alternative allocation ends after four
# evaluations, even one whose fourth score is `inf`; the other three logs (public tournament logs) show at most four
SEARCH_MAX_EVALUATIONS_ALTERNATIVE = 4

# Largest share of the time left that the alternative allocations together may be expected to take when block-AP rounds
# follow; above it they are not tried and the time goes to the rounds. A design choice between two measured runs:
# log run 7 Dec 2026 783a4147 (41 %: the four took 1017 s for 0.4 % of the bytes) and c1f46a95 (15 %: 1396 s unused).
FF_ALT_TIME_SHARE = 0.25

# Share of the target excess (r - 1) below which more evaluations are added: our own choice; in the target log (public tournament log) the third evaluation is always above it
SEARCH_LOW_FRACTION = 0.8

# Estimated bytes of one patch (4-byte value, 2-byte position delta) before zstd: our own estimate; real size from our lab log of the codec benchmark
PATCH_BYTES = 6

# Largest rounding residual (in steps) a latent weight starts from: our own choice, a little under half a step so the
# starting levels do not change; log `ff block-ap layer 1/16: held mse 1.344e-05 -> ...` shows the starting mse is the
# GPTQ result's.
FF_GRID_RESIDUAL_LIMIT = 0.49

# Factor on the gptq search's proposal for the first block-AP round: log of round 1 `alpha=1.042e-06`, `7.951e-07`,
# `4.984e-07` are 1.072, 1.078 and 1.086 times the gptq proposals.
FF_ROUND_FIRST_FACTOR = 1.075

# Relative distance under which a proposal counts as already evaluated: log shows proposals 0.3% and 0.5% from an
# evaluated `alpha` were not run.
FF_ROUND_MIN_STEP = 0.01

# Relative steps of the ladder taken when the proposal is too close to an evaluated c, the first and the next ones:
# log `block-ap round 3 at alpha=1.295e-06` (1.0205 times 1.269e-06), then 1.308e-06, 1.321e-06, 1.334e-06 (1.010 times).
FF_ROUND_LADDER_FIRST = 0.02
FF_ROUND_LADDER_NEXT = 0.01

# Bidik-Pulih (aim at the recovery of block-AP). Sources are named per constant.
# Start value of the recovery share f of a round; log run 5 Dec 2026 783a4147 / c1f46a95: the measured f was 0.33-0.50.
FF_AIM_F0 = 0.30
# Weight of that start value against one measured round: a design choice (no log fixes it).
FF_AIM_W0 = 0.5
# Cap of f. By the code's definition (1 - e_post / e_pre) the f of round 1 of log run 5 Dec 2026 783a4147 is 0.534; 0.6 is a little above.
FF_AIM_F_MAX = 0.6
# Smallest step over the gptq winner's c: the same as FF_ROUND_FIRST_FACTOR (source: log run 5 Dec 2026, see FF_ROUND_FIRST_FACTOR above).
FF_AIM_G_MIN = 1.075
# Largest step: a proposal of the PLAN simulation (PLAN 20261207 3.1). In log run 5 Dec 2026 the real rounds sat at g 1.070 and 1.087-1.299.
FF_AIM_G_MAX = 1.35
# Points with an excess under 0.005 do not enter the fit of the exponent: a noise floor from log run 5 Dec 2026 783a4147 / c1f46a95.
FF_AIM_FIT_MIN_E = 0.005
# Allowed range of the fitted exponent; log run 5 Dec 2026 783a4147 / c1f46a95 fitted 2.54 and 2.11.
FF_AIM_P_RANGE = (1.2, 4.0)
# Evaluator minus miner r: log run 5 Dec 2026 783a4147 / c1f46a95: +0.0029 and +0.0044.
FF_AIM_EVAL_GAP = 0.0045
# Largest step of a follow-up round over the highest c that landed at or under the target: a design choice, no log fixes it.
# Simulation of the RESCOPE-2 lock of 7 Dec 2026: 1.05 against 1.075 moves the mean S by under 0.1 %; when f falls as c rises
# P(r > 1.045) falls from 6.0 % to 2.0 %; one step raises e by 10.8 % (p 2.11) and 13.2 % (p 2.54).
FF_AIM_FOLLOW_MAX = 1.05

# Ratio between the two candidates of a pair of parallel rounds: log `at alpha=5.811e-07, 6.165e-07` is 1.0609 in all
# three rounds.
FF_ROUND_PAIR_RATIO = 1.061

# Share of the remaining time the layers of the first round take: log `(888s for the layers)` of about 2316 s left and
# `(1017s ...)` of about 2595 s.
FF_ROUND_FIRST_SHARE = 0.39

# Share of the remaining time the layers of the first round take when three rounds are planned (the aim needs two
# landed rounds before its follow-up step): three layer budgets and their post-processing then fit in the time left.
# Source: log run 7 Dec 2026 783a4147 (at 0.39 two rounds ran and `243s left` stopped the third).
FF_ROUND_THREE_SHARE = 0.30

# Least share of the second round's layer time the third must get, by the budgets, for three rounds to be planned:
# above FF_ROUND_MIN_TRIM so that a round that overruns still leaves a third. A design choice; the overruns seen are
# small: log run 7 Dec 2026 783a4147 (`745s for the layers` took 753.2 s, `753s` took 732.3 s).
FF_ROUND_PLAN_TRIM = 0.85

# Most steps of one block in a block-AP round: log `1488 steps` in all rounds of runs A and B.
FF_BLOCKAP_MAX_STEPS = 1488

# Least share of the last round's layer time a trimmed round may get: log shows a round trimmed to 586 of 754 s run
# and one of 477 of 741 s not run.
FF_ROUND_MIN_TRIM = 0.7

# Time kept back after a block-AP round for what follows its layers (measure, publish): least 30 s and 1.5 x the larger of
# the post time of the round just done and the longest measurement plus publication seen. Source: text-tourn
# scripts/planner_clock.py:126-127 (RESERVE_FLOOR_SECS = 30.0, RESERVE_K = 1.5) and :202-203 (the write time is always
# in the base); log 5 Dec 783a4147 (`the last round's layers 628s and post 74s`).
FF_ROUND_POST_FLOOR = 30.0
FF_ROUND_POST_FACTOR = 1.5

# Most block-AP rounds: log of run A stops after `block-ap round 6` with 469 s left.
FF_ROUND_MAX = 6

# Share of the free GPU memory the Fisher backward graph may take, the rest is for the logits: our own choice;
# log `peak memory 59.6 GiB` on an 80 GB card.
FISHER_MEMORY_FRACTION = 0.5

# Shortest sequence the Fisher pass backs off to after running out of memory: our own choice; paper GPTQ arXiv 2210.17323
# uses long segments.
FISHER_MIN_TOKENS = 128

# Learning rates the freeform block-AP tries on the first block: the target's log `block-ap lr 3e-05` and log
# `block-ap lr 0.0001` are the two values it used.
FF_BLOCKAP_LR_GRID = (3e-5, 1e-4)

# Rows of one freeform block-AP step: log `block-ap data parallel: ..., 4 + 4 rows a step` (the target's fixed path;
# the freeform path does not print it).
FF_BLOCKAP_ROWS_PER_STEP = 4

# Share of the sequences held out to measure a freeform block's mse: our own choice; log `ff block-ap layer 1/16: held
# mse ...` reports a held-out row set.
FF_BLOCKAP_HELD_FRACTION = 0.05

# Steps of one learning-rate probe: our own choice, two short probes under 10% of the time of one block in
# log `1488 steps, 18s`.
FF_BLOCKAP_LR_PROBE_STEPS = 60

# Steps timed to size a block's step count from a time share: our own choice, a few steps are enough for a median and
# stay far below one block's cost in log `1488 steps, 18s`.
FF_BLOCKAP_TIME_PROBE_STEPS = 5

# Largest share of the free GPU memory that the stored Cholesky factors may take, otherwise they stay on the CPU: our own
# choice; the GPU sizes come from G.O.D/validator/tournament/gpu_requirements.py
FACTOR_GPU_FRACTION = 0.3

# Largest share of the free GPU memory that one batched quantisation call may use: our own choice; log `(21s: quantise 8,
# measure 1, pack 12)` asks for layers of one shape to be quantised together
ZSIC_BATCH_FRACTION = 0.5

# A new evaluation starts only when the remaining time is this many times the longest evaluation plus the longest
# publication: our own choice; log `(21s: quantise 8, measure 1, pack 12)` shows what one evaluation costs
STAGE_RESERVE_FACTOR = 2.0

# Labelled train rows used by the template fit: log `template fit (head): 2000 labelled train rows`
TPLFIT_ROWS = 2000

# Adam steps of the template fit: log `template fit step 300/300`
TPLFIT_STEPS = 300

# Rank of the low-rank update of the output matrix in the template fit: our own choice; the log only says
# `template fit (head)` and `merged into the weights`
TPLFIT_RANK = 16

# Adam learning rate of the template fit: our own choice; log `template 85.15 nats/row` falls to 20.80 in 300 steps
TPLFIT_LR = 1e-3

# Weight of the KL term at the other positions, in template nats: our own choice, one nat of KL costs one template
# nat; log `KL 1.745 nats/row` at the end
TPLFIT_KL_WEIGHT = 1.0

# Fewest labelled train rows for the template fit and scale distillation: our own choice; log `template fit (head):
# 2000 labelled train rows` and `teaches 4000 labelled train rows` are the sizes the target uses
RECOVERY_MIN_ROWS = 1000

# Labelled train rows the teacher teaches in scale distillation: log `kd: the fitted model on cuda:1 teaches 4000
# labelled train rows`
KD_ROWS = 4000

# Snapshots of the scales during scale distillation: log `kd snapshot at step 358`, `717`, `1075`, `1434` of 1434 steps
KD_SNAPSHOTS = 4

# Adam learning rate of the log scale multipliers in scale distillation: our own choice; log `kl 0.83300` falls to
# 0.62713 in 1400 steps
KD_LR = 1e-4

# Steps of the round KD_LR was chosen for: log `kd: 1434 steps of 1434 in 2369s`
KD_REFERENCE_STEPS = 1434

# Largest peak rate of a short scale distillation round: our own choice, ten times KD_LR; log `kd snapshot at step 236:
# 1.28008` (our lab log of a GPU run: at 1e-4 a 236-step round recovered 0.39 of the excess where the target's
# 1434-step round recovered 0.79)
KD_LR_MAX = 1e-3

# Tokens per scale distillation step: the same as the fixed track E2E; log `kd step 200/1434: ... (322s)` is 1.6
# seconds a step
KD_TOKENS_PER_STEP = 8192

# Most passes over the same rows in scale distillation: our own choice; log `kd: 1434 steps of 1434 in 2369s` on 4000
# rows does not print the number of passes
KD_MAX_EPOCHS = 8

# Share of the scale distillation's recovery that the first round expects: log `alpha=1.106e-06` is where the gptq price
# 2.107 = 0.576 + (1.04 - 0.576) / 0.3, a recovery of 0.7 (with its 1434-step rounds). Ours: log `kd c=0.0001479: price
# 1.30656 -> 1.12075 (f=0.504)` (145 steps, our lab log), 0.387 and 0.293 before the rate fix; our own
# choice: 0.9 x 0.504, the same margin the target keeps under its measured 0.79
KD_RECOVERY_PRIOR = 0.45

# Share of the remaining time the first scale distillation round takes: log first round 2369 s of about 5460 s left
KD_FIRST_SHARE = 0.45

# Most scale distillation rounds: our own choice; the log shows two rounds in 2.25 hours
KD_MAX_ROUNDS = 3

# Latent distillation (lkd): after one block-AP round, the levels of the block linears are trained end to end on their
# frozen grid against the teacher, distillation only. Our own choices, fixed with the stage's plan before any run; each
# names the log it is read against.
# Labelled train rows the teacher teaches: a public tournament log (7 Dec 2026, second place) trains on 40000 rows
LKD_ROWS = 40000

# Most passes over those rows in one round: our own choice; the same public log plans 3884 steps on its 40000 rows
LKD_MAX_EPOCHS = 12

# Share of the remaining time the first round takes: the same as KD_FIRST_SHARE (log first round 2369 s of about 5460 s
# left)
LKD_FIRST_SHARE = 0.45

# Prior recovery f a round expects, its weight against the measured ones, and the cap of the blend: our own choice;
# log of our 7 Dec 2026 run: block-AP recovered 0.25 to 0.27
LKD_F0 = 0.50
LKD_W0 = 0.5
LKD_F_MAX = 0.88

# Largest excess r - 1 of a round's source (its quantisation before training): our own choice; the public log of
# 7 Dec 2026 (second place) trains from a source at r 1.0760
LKD_SOURCE_E_MAX = 0.12

# An earlier snapshot replaces the final state only when its priced ratio is lower by more than this: our own choice,
# a little over twice the standard error of r in the log of our 7 Dec 2026 run (0.00174)
LKD_SNAPSHOT_EDGE = 0.004

# Block-AP rounds run before the latent rounds, as insurance: our own choice; log of our 7 Dec 2026 run: its block-AP
# rounds landed at 308.0 and 311.1 MB
LKD_BLOCKAP_ROUNDS = 1

# Extra gap between the calibration ratio and the evaluator's, taken off the target excess: zero until the log of
# the GPU runs measures it
LKD_EVAL_GAP_EXTRA = 0.0

# Step law of the latents: the peak rate of a round of N steps is LKD_WALK / sqrt(0.375 N), so the random walk that
# gradient noise drives stays near LKD_WALK levels at any N: our own choice; log of the public 7 Dec 2026 run
# (second place) plans 3884 steps, where a fixed rate of 0.01 walks about 0.38 level
LKD_WALK = 0.003125

# Bounds of that rate: our own choice; at 0.01 a round of 3400 steps (the size of the public log above) walks about 0.36
# level, the most we allow
LKD_LR_MIN = 0.00001
LKD_LR_MAX = 0.01

# Share of the gptq rounding residual a latent starts with: 1.0 starts it at level + residual, 0.0 exactly on its level,
# half a level from a flip. Our own choice; log of our 12 Dec 2026 A40 run: from the residual start the round-1 price
# rose from 1.05588 to 1.22400 at step 83
LKD_START_RESIDUAL = 1.0

# Fewest seconds left for the stage to arm: our own choice; log of our 7 Dec 2026 run left 2017 s of its 2700 s unused
LKD_MIN_SECONDS = 600.0

# Fewest seconds left for a round after a round the epoch cap ended early: our own choice, half of LKD_MIN_SECONDS
# (log of the same run)
LKD_NEXT_MIN_SECONDS = 300.0

# Most latent rounds: the same as FF_ROUND_MAX (log of run A stops after `block-ap round 6`)
LKD_MAX_ROUNDS = 6

# Smallest step of a round's c over the gptq winner's: the same as FF_AIM_G_MIN (source: log run 5 Dec 2026)
LKD_G_MIN = 1.075

# A round's c stays above this many times the c of a round that landed at or under the target: our own choice; log of
# our 7 Dec 2026 run: two block-AP rounds 0.06 % apart in c landed apart by noise alone
LKD_UNDER_FACTOR = 1.02

# Memory gate of the stage: bytes a trained latent holds (the float32 latent, its gradient, Adam's two moments: paper
# Adam, arXiv 1412.6980), the slack beside the teacher, and the share of the free GPU memory the total may take: our
# own choice; log `peak memory 59.6 GiB` on an 80 GB card
LKD_BYTES_PER_LATENT = 16
LKD_MEMORY_SLACK_BYTES = 4 * 2 ** 30
LKD_MEMORY_FRACTION = 0.80

# Share of the remaining time the template fit may take: log `template fit merged into the weights (811s, ...)` on a
# budget of 8100 s is a tenth
TPLFIT_TIME_SHARE = 0.1

# Fewest steps the template fit must fit in its time share, else it is not run: our own choice;
# log `template fit step 25/300` is the first progress line
TPLFIT_MIN_STEPS = 20

# Safety margin on the largest measured activation bytes per token and layer: log of the target's final JSON
# `bytes_per_token_layer 166259.4` is 1.1 x the largest of `measured [136629.3, 151144.9, 146001.1]`
E2E_MEMORY_MARGIN = 1.1

# Evaluations that follow the end-to-end loop before the worker's exit: the final evaluation of the best state, the
# average's, and the fixed route's measure("after e2e"); log `s7-in1-fx`: after the loop came an evaluation of 11.5 s,
# the average's export and measure, and the worker was killed 5.5 s after `after e2e`
E2E_POST_LOOP_EVALUATIONS = 3

# Number of measurements the margin is taken over: the same log shows three `measured` values
E2E_MEMORY_MEASUREMENTS = 3

# Growth of the estimate after an out-of-memory step: our own choice; the target's log never repeats a step
# (public tournament logs)
E2E_OOM_GROWTH = 1.25

# Share of the free GPU memory that activations may take: our own choice; log `peak memory 59.6 GiB` on an 80 GB card
E2E_ACTIVATION_FRACTION = 0.8

# Share of the cgroup RAM limit above which the page cache is dropped: our own choice; log `StatusCode 137` in the label
# stage (public tournament log)
E2E_RAM_PRESSURE = 0.9

# Code moves, size of one move in code steps: log `move 6, every 16, window 0.15-0.85, thr 0.6, budget 0.5 % of codes`
CODEMOVE_MOVE = 6.0

# Steps between V-steps: log `move 6, every 16, window 0.15-0.85, thr 0.6, budget 0.5 % of codes`
CODEMOVE_EVERY = 16

# Window of the run (share of the steps) in which V-steps happen: log `move 6, every 16, window 0.15-0.85, thr 0.6`
CODEMOVE_WINDOW = (0.15, 0.85)

# Accumulator threshold in code steps: log `move 6, every 16, window 0.15-0.85, thr 0.6, budget 0.5 % of codes`
CODEMOVE_THRESHOLD = 0.6

# Total budget of moves as a share of the codes: log `move 6, every 16, window 0.15-0.85, thr 0.6, budget 0.5 % of codes`
CODEMOVE_BUDGET = 0.005

# Accumulator units that make one code step: log `k 18 / 4096 of a code step per step`
CODEMOVE_UNITS = 4096

# Share of the free GPU memory the int16 accumulators may take: our own choice, replacing the target's condition
# `(Gemma-2 <= 4B, W2, one GPU)`; log `int16 accumulators 3.77 GiB`
CODEMOVE_MEMORY_FRACTION = 0.25

# Real tokens of one end-to-end step: log `e2e step 139 tokens 1.11M`, `step 118 tokens 0.91M`, `step 93 tokens 0.70M`
# show 7.5 to 8 thousand real tokens per step
E2E_TOKENS_PER_STEP = 8192

# Largest model (parameters) that distils on every position: log `e2e KD on every position (gemma2, 2.61B)`,
# not printed in the 6.7B and 8.2B runs
E2E_KD_ALL_POSITIONS_MAX_PARAMS = 4_000_000_000

# Elements of one float32 chunk of the loss's log-softmax (positions x vocabulary): our own choice (one GiB of float32
# a chunk); log `Tried to allocate 4.78 GiB` (our lab log of a GPU run)
LOSS_CHUNK_ELEMENTS = 1 << 28

# Largest difference, relative to the largest logit, between the logits our chunked head makes from the decoder's hidden
# states and the model's own logits at the same positions, before the chunked loss is trusted for a stage: our own
# choice, 2.5 times the bf16 machine epsilon (2^-7 = 0.0078), the rounding the same matmul can differ by when it runs
# on three rows instead of the whole batch (no run has measured it yet: the check logs `the head's logits differ from the
# model's own (max d)` when it fails; our lab log of the memory and time map)
HEAD_CHECK_TOLERANCE = 0.02

# Positions of the first row at which that comparison is made: our own choice, a start, a middle and an end position; see
# the log line of HEAD_CHECK_TOLERANCE
HEAD_CHECK_POSITIONS = 3

# Bytes per logit that the loss holds: our own choice (bf16 logits, their float32 copy, the log-softmax and the
# gradients); log `peak memory 59.6 GiB` on an 80 GB card with a 256k vocabulary
E2E_LOSS_BYTES_PER_LOGIT = 16

# Seconds between two evaluations on the calibration rows: log `e2e step 139 ... (188s)`, `(375s)`, `(562s)` with
# `5s per eval`
E2E_EVAL_SECONDS = 180.0

# End-to-end learning rate for 2-bit weights: paper EfficientQAT arXiv 2407.11062 section 4.1 (E2E-QP)
E2E_LR_2BIT = 2e-5

# End-to-end learning rate for the other bit widths: paper EfficientQAT arXiv 2407.11062 section 4.1 (E2E-QP)
E2E_LR = 1e-5

# Multipliers of the end-to-end learning rate that the probe tries: our own choice (learning-rate search);
# the target's log does not print an end-to-end rate
E2E_LR_GRID = (0.5, 1.0, 2.0)

# Steps of one end-to-end learning-rate probe: our own choice, so that the three probes cost under 5% of the budget in
# the log `e2e plan: 2212s` with 1286 steps
E2E_LR_PROBE_STEPS = 16

# Gradient-norm clip: our own choice; log `clipped 0.07` shows that the gradient is clipped
E2E_CLIP_NORM = 1.0

# Factor on the learning rate per cycle: log `lr x0.5 per cycle`
E2E_CYCLE_DECAY = 0.5

# Floor of the cosine inside one cycle, as a share of the cycle's rate: our own choice; log `kd 0.1212 ... 0.0353`
# falls smoothly over one plan
E2E_CYCLE_FLOOR = 0.1

# Halvings of the rate after which the stage ends: log `e2e plan: 2099s, at most 6 epochs`; the target stops after six
# passes, we after six halvings
E2E_LR_HALVINGS = 6

# Share of the budget spent on the label stage: log `e2e label stage: 1.00 label CE + 0.00 KD from 1387s before the end`
# on a plan of 2774 seconds
E2E_LABEL_SHARE = 0.5

# Decay of the average of the trained parameters: our own choice (snapshot average); log `val` goes up and
# down between evaluations (1.50550, 1.52915, 1.57839)
E2E_AVERAGE_DECAY = 0.98

# Fewest updates an average needs to be compared with the best snapshot: our own choice, same origin as
# E2E_AVERAGE_DECAY (log `val` between evaluations)
E2E_AVERAGE_MIN_UPDATES = 50

# Share of the free cgroup RAM that the teacher cache may take: our own choice; log `(9269 rows, 1.90 GiB)`
E2E_CACHE_RAM_FRACTION = 0.25
