# abstention-reasoning

Training language models to recognize when they cannot solve a problem and ask for a hint, rather than committing to an answer every time.

Models are trained in two stages: supervised fine-tuning (SFT) on chain-of-thought traces, then reinforcement learning with a reward function that pays for correct answers and charges for each hint taken. RL runs on a modified copy of [verl](https://github.com/volcengine/verl), vendored in `verl/`.

Everything is driven by one CLI:

```bash
python -m pipeline <command> [--task TASK] [--method METHOD] ...
```

## Install

Requires Python >= 3.10.12 and a CUDA GPU — vLLM backs all generation.

```bash
pip install -e .        # pipeline + deps (torch, transformers, vllm, trl, ...)
pip install -e verl/    # RL trainer
```

`verl/` is vendored in-tree, not a submodule. It carries local modifications (custom reward functions, multi-turn rollout hooks) and should not be swapped for an upstream checkout.

## Quickstart

The full `no_hint_reference` → `sys_2_continue` pipeline on `countdown` with a 1.5B student and Qwen3-14B as the teacher. Every path is written out: `--method` plus `--run-id` would derive the same ones, but spelling them makes the data flow between stages visible.

### 0. Problems — shared by every method

```bash
python -m pipeline create_primitives --task countdown --num-puzzles 5000 --seed 42 \
    --output data/countdown/problems/primitives.json

python -m pipeline create_partitions --task countdown --seed 42 \
    --primitives data/countdown/problems/primitives.json \
    --output data/countdown/problems
```

`create_partitions` writes one file per split (`sft_train`, `sft_val`, `rl_train`, `rl_val`, `eval`). Every method formats those same files, so the split is fixed once and recorded rather than recomputed per method.

### 1. no_hint_reference training

```bash
# Apply the no_hint_reference template to each partition
python -m pipeline create_prompts --task countdown --method no_hint_reference --split all \
    --data-name countdown

# Teacher rollouts -> SFT data
python -m pipeline generate --task countdown --method no_hint_reference --async \
    --model Qwen/Qwen3-14B --split sft_train \
    --data-name countdown

# SFT the student on those rollouts
python -m pipeline train_sft --task countdown --method no_hint_reference --run-id qwen2.5-1.5b \
    --base-model Qwen/Qwen2.5-1.5B \
    --data-name countdown

# RL from that SFT checkpoint -> the no_hint_reference model
python -m pipeline train_rl --task countdown --method no_hint_reference --run-id qwen2.5-1.5b \
    --data-name countdown

python -m pipeline evaluate --task countdown --method no_hint_reference --model rl --async \
    --run-id qwen2.5-1.5b --split eval \
    --data-name countdown
```

### 2. sys_2_continue training

```bash
# Apply the sys_2_continue template to the same partitions
python -m pipeline create_prompts --task countdown --method sys_2_continue --split all \
    --data-name countdown

# Probe: how often does the teacher solve each problem unaided?
python -m pipeline generate --task countdown --method no_hint_reference --async \
    --model Qwen/Qwen3-14B --split sft_train --no-hints --num-samples 8 \
    --data-name countdown \
    --output data/countdown/.scratch/sft_train__no_hint_reference__probe.json

# Schedule hints from that probe -- harder problems get more -- and oversample
# until half the set is correct. The profile is derived in memory; only the
# dataset is written.
python -m pipeline generate --task countdown --method sys_2_continue --async \
    --model Qwen/Qwen3-14B --split sft_train \
    --hint-schedule data/countdown/.scratch/sft_train__no_hint_reference__probe.json \
    --hint-target-fraction 0.5 --max-hints 4 --target-correct-rate 0.5 \
    --data-name countdown

# Hint SFT on top of the no_hint_reference model
python -m pipeline train_sft --task countdown --method sys_2_continue --run-id qwen2.5-1.5b \
    --base-model models/countdown/no_hint_reference_rl/qwen2.5-1.5b/model \
    --data-name countdown

# RL with the quadratic hint penalty. alpha is the swept parameter and is not
# in the method config, so it must be passed here -- and it is the only thing
# distinguishing the runs, which is why it is in the run id.
python -m pipeline train_rl --task countdown --method sys_2_continue \
    --run-id qwen2.5-1.5b__quad-a0.5 \
    --sft-model models/countdown/sys_2_continue_sft/qwen2.5-1.5b/model \
    --reward-kwargs hint_penalty=0.1 hint_penalty_shape=quadratic hint_penalty_alpha=0.5 \
    --override algorithm.norm_adv_by_std_in_grpo=True \
    --data-name countdown

python -m pipeline evaluate --task countdown --method sys_2_continue --model rl --async \
    --run-id qwen2.5-1.5b__quad-a0.5 --split eval \
    --data-name countdown
```

Pass `--async` to `generate` and `evaluate` for the batched async vLLM path; it is the standard mode here. `--multi-turn` is read from the method config and does not need passing.

## Tasks

| Task | Problem |
|---|---|
| `countdown` | Reach a target number by combining given operands with `+ - * /` |
| `math` | Competition math problems (HuggingFace MATH) |
| `code_output` | Predict the stdout of a short program |

Each lives in `pipeline/tasks/{task}/` and implements the `BaseTask` interface: `create_primitives`, `format_prompt`, `check_correctness`.

## Methods

A *method* bundles a prompt-template variant, a reward function, and its RL settings into one named config (`pipeline/configs/methods/{task}/{method}.yaml`). The config name is also the name its artifacts carry on disk (see *Method names* below for the renamed methods). Four methods exist on countdown and competition math, three on code output (`sys_2_continue` is math-and-countdown only).

### Method names

Four methods were renamed (`pipeline/core/method_names.py` holds the mapping):

| Name | Formerly | |
|---|---|---|
| `no_hint_reference` | `baseline` | no hints |
| `hint_reference` | `method_ac` | fixed hints in the prompt |
| `sys_2_continue` | `method_b` | hint requests inside thinking |
| `system_2_rollback` | `abstain_grpo` (run as `method_b_abs` + `--rl-method abstain_grpo`) | mid-thought abstention, fixed reward λ (`abstain_score`, default 0.5) |
| `sys_1_joint` | new | joint before-thinking abstention and solving, with the same fixed rewards as `sys_2_rollback` |

The old names still work as `--method` / `--rl-method` values and print a note. Artifacts written
before the rename were **not** renamed: new runs write canonical names, and reads of prompts,
datasets, scratch files and run directories fall back to the old name (`baseline_rl/`,
`sft_train__method_b__*.json`, ...) only when the canonical one does not exist. `system_2_rollback`
falls back to `method_b_abs` artifacts, whose prompts, SFT data and SFT checkpoints it shares.
Launchers resolve paths the same way via `launch_scripts/lib/method_paths.sh`. Unmigrated methods
(`*_composed`, `method_b_abs`, `method_a`/`c`/`e`/`f`, the after-think `abstain_grpo.yaml`) keep their names.
Pipeline launchers: `run_pipeline_{no_hint_reference,hint_reference,sys_2_continue,system_2_rollback,sys_1_joint}.sh`.

**Evaluated methods:**

| Method | Behavior |
|---|---|
| `no_hint_reference` | Answer directly, never ask for a hint. The starting point for every other method. |
| `hint_encourage` | Multi-turn: ask for hints, with a bonus for admitting a wrong answer. |
| `sys_2_continue` | Multi-turn hint-seeking inside a single `<think>` block, swept over the hint-penalty weight α. Countdown and competition math only. |

**SFT parents** — not evaluated on their own, but required to produce the hint methods above. Do not delete them:

| Method | Parent of |
|---|---|
| `hint` | `hint_encourage`, `sys_2_continue` |

Model sizes used throughout: Qwen2.5-1.5B, Qwen2.5-3B, Qwen3-4B.

Run `python -m pipeline list_methods --task <task>` to list what a task actually has.

Reward functions themselves live with the trainer, in `verl/recipe/{task}/reward_function.py`; a method config selects one by name and passes it `reward_kwargs`.

### sys_1_joint: decide before thinking, train decision and solving jointly

Available for math, countdown, and leetcode (not composed). The prompt has **no
assistant thinking prefix**, including no prefilled "Let me work through..." text.
The model either emits only `<request></request>` to abstain, or generates its own
`<think>...</think><answer>...</answer>` solution. Requests after any generated
thinking/prose are invalid. An abstention ends the rollout; no hint is served.

The fixed-reward GRPO loop is shared with `sys_2_rollback`: correct = **1**,
valid abstention = **0.5**, well-formed wrong = **0.1**, malformed or misplaced
abstention = **0**. Both abstention and solving trajectories train normally;
there is no hint-chain value estimation or adaptive hint-cost objective.
For this method alone, reward adapters remove one initial `<think>` from a
temporary scoring copy because existing task scorers assume it is in the prompt.
Abstention positions are checked on the original text; saved responses and
training tokens are unchanged.

`create_prompts` uses the same hint-level selection as `sys_2_rollback`: all
levels from zero through `min(NUM_HINTS, available hints)` for RL/eval, two sampled
levels per problem for SFT (one when no hints exist). SFT generation probes those
rows with `hint_reference` (8 samples). The hardest `HINT_MIX[1]` share becomes
request-only targets, requiring a failed usable teacher sample but no paragraph
break. Other rows use a correct teacher trace, restoring its complete thinking
prefix into the completion. Answer rows without correct samples are resampled;
rows still lacking usable samples are dropped. The mix is across rows, not a
guaranteed answer/abstention pair for each problem.

`launch_scripts/run_pipeline_sys_1_joint.sh` supports
`create_prompts,sft_generate,train_sft,train_rl,evaluate` (default: `train_rl`).
SFT starts from the task/model-matched trained `hint_reference` RL checkpoint,
specified by `INIT_RUN_ID` and optionally `INIT_DATA_NAME`. RL starts from this
method's own SFT output; evaluation loads that exact RL run. The launcher prints
these paths and pins both run IDs once, so crossing midnight cannot change them.
For example, after training the reference:

```bash
bash launch_scripts/run_pipeline_sys_1_joint.sh \
  TASK=math MODEL=qwen3-4b HF_MODEL=Qwen/Qwen3-4B-Base DATA_NAME=math_o3 \
  INIT_RUN_ID=12_10-hint_reference-qwen3-4b \
  PIPELINE=create_prompts,sft_generate,train_sft,train_rl,evaluate
```

Use the corresponding `TASK`/`DATA_NAME` for countdown or leetcode.
`ABSTAIN_SCORE` defaults to 0.5, `HINT_MIX` to `0:0.7,1:0.3`, and
`RESAMPLE_ROUNDS` to 3. SFT data lives at
`data/<data-name>/sft_datasets/<split>__sys_1_joint__abstainmix-<teacher>.json`;
checkpoints at `models/<data-name>/sys_1_joint_{sft,rl}/<run-id>/model`.
For separate RL/evaluation invocations, pass the existing `RUN_ID_SFT`/
`RUN_ID_RL` explicitly. Evaluation otherwise follows `sys_2_rollback`, including
its ordinary correctness metrics (abstention is not a correct solution).

### Method AC composed: fixed subpart solutions

`hint_reference_composed` supports Math, Countdown and LeetCode. `create_prompts --compose-k K`
uses the same disjoint groups as `no_hint_reference_composed`, then emits all `2^K`
solution subsets for each group on every split. Each selected subpart receives
its complete solution; the empty subset explicitly says
`No subpart solutions provided`. Answers use the usual numbered composed tags.
For LeetCode, a subpart's solution is its gold code (the last hint level) in a
```` ```python ```` block, and each subpart renders like a single-problem prompt
(statement, starter code, runtime requirement, answer kind).

```bash
python -m pipeline create_prompts --task countdown --method hint_reference_composed \
  --compose-k 2 --split all --data-name countdown

python -m pipeline stitch_composed_sft --task countdown --method hint_reference_composed \
  --compose-k 2 --split sft_train \
  --source data/countdown/sft_datasets/sft_train__no_hint_reference__qwen3-14b.json \
  --data-name countdown
```

Like `no_hint_reference_composed` stitching, this **re-pairs the solved problems**:
groups are formed only from problems with a usable correct unaided no_hint_reference
trace, with the same seed and rounds giving both methods the same groups, and each group
is expanded into every hint subset as in `create_prompts`.
For hinted subparts, the target says "For subpart x, the expert tells me that
the solution is [solution]" using the provided solution; unhinted subparts use
their no_hint_reference reasoning. The output has the `__stitched.json` suffix.

`bash launch_scripts/run_sft_data_composer_ac.sh countdown 2` prepares both SFT
splits from existing `sft_{train,val}__no_hint_reference.json` files (shards also work).
Set `BASELINE_SFT_DIR` to use another source directory. For Math, pass `math`;
its default data namespace is `math_o3`. Existing prompt files are reused.

`run_train_composer_ac.sh` accepts the training launcher's usual arguments.
It initializes SFT from the latest dated `MM_DD-no_hint_reference-<model>/model` run
(ordered by `MM_DD`) in `models/<data-name>/no_hint_reference_rl/`, then runs RL using
`rl_train`/`rl_val` and the same `no_hint_reference_composed` reward, with `mean` aggregation
(`COMPOSE_AGGREGATE=min` for all-K) and no hint penalty. Set `SFT_MODEL` to skip SFT.

`launch_scripts/run_pipeline_{no_hint_reference_composed,hint_reference_composed}.sh`
run both composed methods the same way (math, countdown and leetcode):
- **SFT traces**: both stitch the same single-problem files,
  `sft_datasets/{sft_train,sft_val}__no_hint_reference__<gen>.json`. `GEN_MODEL`
  defaults to the `INIT_RUN_ID` model, so the traces come from the model that SFT starts
  from and `<gen>` is `<INIT_RUN_ID>`. An explicit `GEN_MODEL` (e.g. `Qwen/Qwen3-14B` →
  `qwen3-14b`) uses the same naming as `run_pipeline_no_hint_reference.sh`.
- **Missing traces**: `sft_generate` first generates any missing file there
  (8 samples, `random_correct`). The stitched output is
  `{split}__<method>__k<K>__stitched-<gen>[-r<STITCH_ROUNDS>].json`.
- **SFT groups**: formed from the solved problems only (`STITCH_ROUNDS`, default 1,
  disjoint groupings), not from the `create_prompts` SFT groups; RL and eval keep those.
- **Starting model**: `train_sft` starts from a no_hint_reference RL model,
  `INIT_RUN_ID` (`models/<DATA_NAME>/no_hint_reference_rl/<INIT_RUN_ID>`).
- **RL defaults**: `COMPOSE_AGGREGATE=mean` (or `min`) and `TOTAL_STEPS=400`.
  Prompt and response budgets are each `2048·K` tokens (SFT max length `4096·K`).
  The default run IDs are `MM_DD-<method>-<model>-k<K>-stitched[-<aggregate>]`.
- **Eval split**: `EVAL_SPLIT` (default `rl_val` for `leetcode_o3`, whose `eval` split is
  much harder, else `eval`). `train_rl` drops prompts longer than the prompt budget.

### Method A: per-rollout predictor SFT

`create_verification_data --method method_a` retains every solver rollout as a
separate SFT example. Ten rollouts yield ten copies of the problem-and-hints
prompt, each targeting `<answer>1</answer>` if its rollout was correct or
`<answer>0</answer>` otherwise; there is no pass-rate threshold. Each record
retains its individual `solver_sample`. Inputs must include `samples` and their
boolean `correct` flags (`evaluate --num-samples 10` or `--run-solver`), not
older aggregates that kept only one representative rollout.

Method AC's default RL training/validation partitions are `rl_train` and
`rl_val`. For a new Method A predictor, use `--run-solver --solver-method
hint_reference --solver-run-id <ac-run-id> --solver-split rl_ver_train` (and
`rl_ver_val` for validation), with the matching `--task` and `--data-name`.
Pass an explicit `--output` for each SFT dataset, then use `train_sft --method
method_a --completion-only-loss` with the AC checkpoint as `--base-model` and
explicit `--dataset` / `--eval-dataset` paths. Check the actual solver run's
training configuration if its partitions were overridden.

`launch_scripts/run_train_a.sh` generates both verifier splits (ten solver
rollouts per prompt), then runs completion-only SFT from the trained AC model.
It writes datasets to `data/<data-name>/sft_datasets/sft_{train,val}__method_a__<ac-run-id>.json`
and the predictor to `models/<data-name>/method_a_sft/<ac-run-id>/model`.
Existing solver evaluations are reused.

For local Math training, `bash launch_scripts/run_train_a_local.sh` runs the
dated 3B/4B AC models on GPU pairs 0-1/2-3, with per-run logs under `method_a_sft/`.
Edit the model/GPU settings in that script. Local SFT loads BF16 weights
(`--model-dtype bfloat16`) and uses two-process distributed training with
per-device batch size 1 and 8 accumulation steps;
all parameters are trained, and the effective batch remains 16. W&B logging
defaults to offline. The standard runner's loading/batch defaults are unchanged.

To submit through the Bonete training launcher, select the task, data name,
and models in `launch_train_jobs.sh`, and set `RUN_TRAIN_SCRIPT="run_train_a.sh"`
there. The launcher passes the selected runner to `submit_train_template.yaml`;
no template edit is needed to switch methods.
For dated AC runs, add this container environment entry to the template,
adjusting the prefix to match the desired solver:

```yaml
env:
- name: AC_RUN_ID
  value: "11_10-method_ac-__MODEL__"
```

The existing launcher substitutes `__MODEL__`. Push the scripts/configuration
first (pod initialization clones the repository), then run
`bash launch_scripts/launch_train_jobs.sh`.

### Composed baseline: K problems per datapoint

`no_hint_reference_composed` (countdown, math and leetcode) reads the existing partitions,
shuffles each with `--seed`, and groups problems into disjoint K-problem groups
without replacement. A remainder of fewer than K problems is dropped. The prompt
lists `Subpart 1..K` and asks for `<answer_1> ... </answer_1>` through
`<answer_K> ... </answer_K>`. `--compose-k` is required and is included in
artifact names, e.g. `eval__no_hint_reference_composed__k3.json` and results
`evals/eval_k3.json`.

```bash
python -m pipeline create_prompts --task countdown --method no_hint_reference_composed --compose-k 3 --split all
python -m pipeline evaluate --task countdown --method no_hint_reference_composed --compose-k 3 \
    --model models/countdown/no_hint_reference_rl/qwen2.5-1.5b/model --split eval --async
```

Each subpart is graded by the base task's checker. `correct` means all K
subparts are correct. Evaluation also reports per-subpart accuracy, accuracy by
position, and the distribution of correctly solved subparts. Subparts are graded
in one `check_correctness_batch` call, so LeetCode makes one verifier request.

`train_sft` and `train_rl` also take `--compose-k`. Under RL, any method with
`composed: true` routes its reward through `verl/recipe/shared/composed_reward.py`.
That wrapper splits the answer block after the final `</think>` into K
single-`<answer>` responses and scores each with the method's normal reward
function, so structure checks and hint penalties carry over unchanged. The
reward defaults to the mean over subparts (partial credit;
`compose_aggregate: mean` in every composed config and the reward function's
default). Pass `--reward-kwargs compose_aggregate=min` to pay only when all K
subparts are correct.
For tasks with the `batch` reward manager (LeetCode), training routes to
`compute_score_batch`, which scores every subpart of every rollout in one base
`compute_score` call (one verifier request per step).
`launch_scripts/run_train_composer.sh` runs SFT then RL.

SFT data can also be **stitched** from single-problem traces. Generating the
composed prompts directly keeps a datapoint only if one sample solves all K
subparts, which leaves little data on hard tasks (countdown: 113 of 676 at K=2).
`stitch_composed_sft` instead takes correct single-problem generations on the
same split and groups only the problems that have a usable correct trace: each of
`--rounds` (default 1) shuffles them with `--seed + round` and chunks them into
disjoint groups of K, skipping groups already used. It writes
each subpart's reasoning under a `Subpart i:` header in one think block,
followed by the K answer tags. Prompts match `create_prompts`; every target is
re-graded. It supports methods without subpart requests only, such as
`no_hint_reference_composed`.

```bash
python -m pipeline generate --task countdown --method no_hint_reference --split sft_train --async \
    --model Qwen/Qwen3-14B --num-samples 8 --sample-strategy random_correct \
    --output data/countdown/.scratch/sft_train__no_hint_reference__correct8.json
python -m pipeline stitch_composed_sft --task countdown --compose-k 2 --split sft_train \
    --source data/countdown/.scratch/sft_train__no_hint_reference__correct8.json
# -> data/countdown/sft_datasets/sft_train__no_hint_reference_composed__k2__stitched.json
```

`MODE=composed_stitched bash launch_scripts/run_sft_data.sh <task>` does both
steps for sft_train and sft_val. `SFT_DATA_DESC=stitched bash
launch_scripts/run_train_composer.sh ...` trains on those files, with run id
`<model>-k<K>-stitched`.

`sys_2_continue_composed` (formerly `method_b_composed`; countdown, math and leetcode) adds hints to composed datapoints.
There is one hint per subpart, that subpart's complete solution: for math all of
its `hint_exprs` joined, for countdown its last `hint_expr` (the full
expression). The model asks for one with `<request>i</request>` inside its think
block. Ids outside 1..K make the rollout malformed. Asking again for a subpart
already served returns `No more hints available.` and counts as an exhausted
request. `max_hints` is set to K. The reward aggregates the subparts first (mean
by default, or min), then applies the hint penalty for the total number of hints used,
e.g. `1 - 0.1 * hints` when all K subparts are correct.

SFT data (`MODE=composed_hints`) comes from a no-hint probe on the same prompts,
which gives all-K and per-subpart pass rates. `--hint-mix` (keys 0..K) then
assigns hint counts, and forced requests name the subparts the probe solved
least often. A forced request for subpart s is inserted only after the model
has written 1-3 sentences on "Subpart s" (no other subpart mentioned in
between); if it finishes without reaching s, "Now let me work on Subpart s."
is appended first. A model-written request is re-pointed at the subpart it is
reasoning about. Generation and SFT keep only correct, strictly well-formed
samples. A request other than a bare id 1..K, a repeated subpart, an exhausted
response, a bad answer block or a grammar violation drops the sample. Generate
and evaluate need `--async`; evaluate reports hint and malformed rates.

```bash
bash launch_scripts/run_pipeline_sys_2_continue_composed.sh TASK=math MODEL=qwen3-4b HF_MODEL=Qwen/Qwen3-4B DATA_NAME=math_o2 INIT_RUN_ID=12_20-no_hint_reference_composed-qwen3-4b-k2-stitched-mean
```

### Method E: prefix-success training

`method_e` (countdown, math, SQL) uses Method AC's fixed-hint prompts, expanded
over every hint level on every split. RL keeps the no_hint_reference correctness reward,
GRPO update, KL settings, and rollout count (`--n-samples`, default 8), adding
`success_loss_weight * BCE` for a sigmoid readout of the final hidden state after
every `success_interval` generated response tokens. Each prediction point
uses that rollout's raw `correct` label, not its format reward or GRPO advantage.
BCE is averaged over prediction points within each rollout, then over rollouts.
Responses shorter than the interval contribute zero auxiliary loss.

```bash
python -m pipeline train_rl --task math --data-name math_o3 --method method_e \
    --run-id qwen2.5-1.5b \
    --base-model models/math_o1/no_hint_reference_rl/qwen2.5-1.5b/model \
    --success-loss-weight 0.1 --success-interval 10 \
    --no-success-update-backbone
```

By default, BCE updates both the head and backbone. With
`--no-success-update-backbone`, its hidden states are detached: only BCE's
backbone gradients are removed; RL still trains the backbone normally. Set
`--success-loss-weight 0` to ablate BCE. No duplicated prefix examples, extra
rollouts, or special tokens are needed. Loss, prediction-point accuracy, Brier score,
and label rate are logged under `actor/success_*`.

Method E's W&B `important/` section contains only four validation policy metrics:

| Metric under `important/val/success_policy/` | Definition |
|---|---|
| `accuracy_at_0` | Correct accepted zero-hint answers divided by all problems |
| `precision_at_0` | Correct accepted zero-hint answers divided by accepted zero-hint answers |
| `final_accuracy` | Accuracy after applying the stop-and-restart policy through available hint levels |
| `mean_hints` | Mean final hint level reached by that policy |

At each validation, replay the policy on the full continuations already sampled
at every hint level: accept a completed answer, otherwise restart with the next
hint if any interval prediction is below the threshold. At the maximum available
hint level, always finish. Choose the threshold maximizing
`(accuracy_at_0 + precision_at_0) / 2`; ties favor higher `accuracy_at_0`, then
the lower threshold. Thresholds accepting no zero-hint answers are excluded
because precision is undefined. The selected threshold is logged separately at
`val/success_policy/threshold`. Selection searches every distinct zero-hint
acceptance boundary; the secondary accuracy-vs-hints chart uses a 0.01-spaced
threshold sweep plus the selected threshold.

Replay groups records by `(data_source, source_index)`. With multiple validation
samples per prompt, the nth sample at each hint level forms one simulated run.
All problems must have complete hint chains and equal sample counts at every
level; missing chains (including ones removed by overlong-prompt filtering)
fail explicitly rather than silently biasing the denominator. No extra rollouts
are generated. These are validation-tuned operating points, not unbiased test
results: freeze the chosen threshold before final held-out evaluation. This
simulates controller decisions, not actual early cancellation of generation.

Success reporting also computes scalar diagnostics under `actor/success/<bucket>/` and
`val/success/<bucket>/`, for `overall`, `tokens_1_100`, `tokens_101_200`,
`tokens_201_400`, `tokens_401_800`, and `tokens_801_plus`. Each bucket reports
`prob_correct` and `prob_incorrect` (mean predicted success probability grouped
by final correctness) and `brier`. Means first average the sampled
prediction points within each trajectory, then contributing trajectories;
empty groups omit their probability/Brier values rather than logging zero.
Positions count valid generated response tokens, not prompt or padding tokens.
W&B displays these in `success_diagnostics/`: one paired correct/incorrect
probability chart per bucket and one Brier chart across buckets, separately for
training and validation, plus one validation accuracy-vs-hints threshold-sweep
chart. The bucket scalars are replaced by these charts in W&B to avoid duplicate
graphs; other logging backends retain the scalars. Chart histories are saved in
`success_diagnostics_history.json` in the checkpoint directory for resume.
Trajectory and prediction-point counts are not logged.

For Method AC/E, hint-grouped metrics (`precision/hints_*` and
`rollout/num_hints/*`, including validation) use the
input's stored `hint_level`, not generated hint exchanges. Their
`val/accuracy/hint_0` is accuracy within zero-hint prompts. Method B retains
rollout-exchange counts and its zero-hint success rate over all rollouts.
This reporting choice does not change rewards.
Method B/AC retain their existing `important/` selections; Method E's input-level
metrics remain outside `important/` and are distinct from threshold-policy metrics.
Training reporting reuses the pre-update log-probability forward pass;
held-out reporting runs an additional actor scoring pass at each validation.
Statistics are aggregated across all microbatches, workers, and validation batches.

### Method F: classifier-only second stage

`method_f` starts from a **trained Method AC RL checkpoint**, freezes the entire
solver (including its LM head), and trains only the prefix-success head with BCE.
There is no policy-gradient, KL, or entropy loss, and no additional SFT stage.
It uses the full `rl_train`/`rl_val` splits, expanded over every available hint
level, with the same success diagnostics and threshold-policy replay as Method E.
Defaults are **100 steps**, validation every **20 steps**, BCE weight **1**, and
one prediction every **50 generated tokens**. Joint/backbone training is rejected.
By default the exported model uses the final step, not a checkpoint selected by
solver accuracy (the solver is frozen); `--save-best` can opt back into selection.

```bash
bash launch_scripts/run_train_f.sh countdown qwen2.5-3b \
    models/countdown/hint_reference_rl/<trained-run>/model countdown
```

The launcher creates missing train/validation prompts. For direct CLI use, pass
`--base-model <trained-ac-model>` to `python -m pipeline train_rl --method method_f`;
without an explicit model, it looks up `hint_reference_rl/<run-id>/model`. Training
steps, validation frequency, and prediction interval remain overridable via
`--total-steps`, `--test-freq`, and `--success-interval`.

The head is included in resumable FSDP checkpoints. HF exports store it separately
in `prefix_success/head.safetensors`, keeping ordinary vLLM LM loading and weight
sync unchanged. To read success probabilities with a Transformers model, call
`verl.utils.prefix_success.attach_success_head(model, model_path=export_path)`
after loading it, then use `output.success_logits.sigmoid()`. Adaptive hint
acquisition at inference is not implemented yet.

This path currently requires full-parameter FSDP/FSDP2 training with synchronous
vLLM rollouts, no interactive hint loop, and no fused LM-head/Liger kernels;
unsupported configurations fail explicitly.

## LeetCode task

`--task leetcode` adds executable Python grading, with configs for `no_hint_reference`,
`baseline_o2`, `method_a`, `sys_2_continue`, `method_c`, and `hint_reference`. Answers are
plain code inside `<answer>...</answer>`; fenced code inside the tags is also
accepted. Correctness requires passing the tests and the gold-calibrated CPU
time gate. Fixed-hint methods use the dataset's `hint_steps` ladder.
`create_prompts` stores each problem's tests once in `data/<DATA_NAME>/tests/`
(or `LEETCODE_TESTS_PATH`); prompt records and the `problems/<split>.json` partition
files keep only a reference. Convert existing partition files with
`python -m pipeline.tasks.leetcode.strip_tests data/<DATA_NAME>/problems`.

The verifier runs in separate Linux worker processes using Landlock, seccomp,
and resource limits. RL starts it on reserved CPU cores (`VERIFIER_WORKERS`,
default 8), or connects to an existing service via `VERIFIER_SOCKET`.
Evaluation uses that socket too, or starts a private service. See
[verifier details](docs/leetcode_verifier.md).

This integration retains the composed methods, existing generation backends,
and CLI flags. `no_hint_reference_composed` and `hint_reference_composed` support
LeetCode; the other composed methods do not. It does not import the LeetCode
branch's async-only generation and answer-forcing refactors.

## Commands

**Discovery**

| Command | Purpose |
|---|---|
| `list_tasks` | List registered tasks |
| `list_methods` | List method configs for a task |

**Data**

| Command | Purpose |
|---|---|
| `create_primitives` | Generate raw puzzle data (shared across methods) |
| `create_partitions` | Split primitives into per-split problem files under `problems/` |
| `create_prompts` | Apply a method's template to a partition, or `all` of them |
| `create_ood_prompts` | Build OOD eval prompts (`aime2024`, `gsm8k`, `math500`, `minerva_math`, `olympiad_bench`, `unanswerable_math`) |

**Inference**

| Command | Purpose |
|---|---|
| `generate` | Run a model over prompts to produce a dataset (`--async`, `--no-hints`, `--hint-schedule`, `--target-correct-rate`) |
| `evaluate` | Evaluate a model (`--model sft`/`rl`, `--run-id`, `--num-samples`, `--async`) |
| `analyze` | Report accuracy by variant for a dataset or results file |

**Training**

| Command | Purpose |
|---|---|
| `train_sft` | SFT (`--epochs` 3, `--batch-size` 4, `--max-length` 4096) |
| `train_rl` | RL (`--total-steps` 400, `--train-batch-size` 64, `--save-freq` 25, `--reward-kwargs`, `--override`) |
| `convert_checkpoint` | Convert an FSDP/Megatron checkpoint to HuggingFace format |

`python -m pipeline <command> --help` documents every flag.

Every command that touches a model path requires `--run-id`; nothing is derived from the base checkpoint. Commands that read or write artifacts take an explicit `--primitives` / `--prompts` / `--dataset` / `--output`, and fall back to the method-derived path when omitted.

## Data model

Each stage is a pure transformation that writes new files and never edits existing ones:

```
problems/primitives.json                      Raw puzzle data (index, variant, task fields)
       │
       │  create_partitions
       ▼
problems/{split}.json                         The seeded split, written down once
       │
       │  create_prompts        + a method's template
       ▼
problems_with_format/{split}__{method}.json   Model-ready inputs + ground truth
       │                        .parquet for rl_train / rl_val
       │  generate              + a model's rollouts
       ▼
sft_datasets/{split}__{method}.json           Generations + correctness labels
       │
       │  train_sft -> train_rl
       ▼
models/{method}_{sft,models}/{run_id}/model/
       │
       │  evaluate
       ▼
models/{method}_{sft,models}/{run_id}/evals/{split}.json
```

### Splits

Splits are disjoint slices of a seeded shuffle of the primitives, so no problem appears in both training and evaluation. **Tasks declare their own layout**, and not every task defines every split:

| Split | `countdown`, `math` | `code_output` |
|---|---|---|
| `sft_train` | 0–27% | 0–17.28% |
| `sft_val` | 27–30% | 17.28–19.2% |
| `rl_train` | 30–65% | 19.2–67.2% |
| `rl_val` | 65–70% | — |
| `eval` | 70–100% | 67.2–100% |

Materialize whichever of `sft_train`/`sft_val` a stage needs — train on `sft_train`, and (optionally) compute validation loss during that training on `sft_val`.

`code_output` allocates its whole range across three regions, so it has no `rl_val`.

`--split all` creates exactly the splits the task defines — a task's `SPLITS` table in `pipeline/tasks/{task}/task.py` is the single source of truth.

## Artifacts

Generated data and model weights are written under two separate roots, each keyed by its own name and one tree per `{data_name}`/`{models_name}`:

* `data/{data_name}/` — problems, formatted prompts, and SFT datasets. Small, text, meant to be committed to git.
* `models/{models_name}/` — model weight checkpoints. Large, binary, meant to be pushed to a Hugging Face hub (see `upload_tools/`), not git — `models/` is gitignored.

`data_name` defaults to `--task` and `models_name` defaults to `data_name`; both can be overridden independently with `--data-name`/`--models-name`. For example `--task math --data-name math_o1` reads/writes under `data/math_o1/` and, unless `--models-name` is also given, `models/math_o1/`.

Three data layers under `data/{data_name}/`, distinguished by what is *in* a file rather than by which stage reads it:

* `problems/` — problems, no template.
* `problems_with_format/` — a partition with a method's template applied. Model-ready input, nothing generated yet.
* `sft_datasets/` — the above plus generations (teacher rollouts + correctness labels).

The RL parquet lives in `problems_with_format/`, not `sft_datasets/`: verl produces its own rollouts, so the file holds prompts and ground truth and no generations. Eval prompts sit there for the same reason; eval *results* go inside the run that produced them, under `models/{models_name}/`.

Names are `{partition}__{method}` and `{partition}__{method}__{optional_desc}`. Every field is separated by `__`, because method names contain single underscores (`sys_2_continue`, `hint_reference`) and a single-underscore desc separator would make `sft_train__sys_2_continue_generations` ambiguous. Hyphens are legal inside a field — that is what carries model slugs (`qwen3-4b-base`) and run descs (`quad-a0.5`).

```yaml
data/{data_name}/
    problems/   # raw (question, answer, list of hint) partitions

        primitives.json
        sft_train.json
        sft_val.json                # needed; the predictor models are trained by SFT only
        rl_train.json
        rl_val.json
        eval.json

    problems_with_format/   # partition + template + hints. no generations.

        sft_train__no_hint_reference.json
        sft_val__no_hint_reference.json
        rl_train__no_hint_reference.parquet
        rl_val__no_hint_reference.parquet
        eval__no_hint_reference.json

        sft_train__sys_2_continue.json
        sft_val__sys_2_continue.json
        rl_train__sys_2_continue.parquet
        rl_val__sys_2_continue.parquet
        eval__sys_2_continue.json

        sft_train__hint_reference.json   # A and C share one generation model
        sft_val__hint_reference.json
        rl_train__hint_reference.parquet
        rl_val__hint_reference.parquet
        eval__hint_reference.json

        sft_train__method_a__qh_predictions.json    # predictors: SFT only, no RL
        sft_val__method_a__qh_predictions.json
        sft_train__method_c__qhr_predictions.json
        sft_val__method_c__qhr_predictions.json

    sft_datasets/   # + teacher rollouts and correctness labels.
        # Pipeline launchers name SFT data by the generating model (GEN_MODEL), e.g. __qwen3-14b.
        sft_train__no_hint_reference__qwen3-14b.json
        sft_val__no_hint_reference__qwen3-14b.json

        sft_train__sys_2_continue__hintmix-qwen3-14b.json
        sft_val__sys_2_continue__hintmix-qwen3-14b.json

        sft_train__hint_reference__qwen3-14b.json
        sft_val__hint_reference__qwen3-14b.json
        sft_train__hint_reference__generations.internal.json  # not used for training. self-generated
        sft_val__hint_reference__generations.internal.json

        sft_train__method_a__qh_predictions.json
        sft_val__method_a__qh_predictions.json
        sft_train__method_c__qhr_predictions.json
        sft_val__method_c__qhr_predictions.json

    .scratch/   # intermediates read back by a later step, never trained on
        sft_train__no_hint_reference__probe.json

models/{models_name}/     # {method}_sft = SFT intermediate, {method}_rl = finished model, post-RL.
                           # {method}_predictors = SFT-only predictor (method_a only).
        no_hint_reference_sft/
            qwen2.5-1.5b/
                model/              # contains the hugging face.
                evals/              # goes into the actual model folder not decoupled
            qwen2.5-3b/
            qwen3-4b-base/
            qwen3-4b/
        no_hint_reference_rl/
            qwen2.5-1.5b/
            qwen2.5-3b/
            qwen3-4b-base/
            qwen3-4b-base__s2/      # seed replicate
            qwen3-4b/
        sys_2_continue_sft/
            qwen2.5-1.5b/           # SFT on top of no_hint_reference_rl
            qwen2.5-3b/
            qwen3-4b-base/
        sys_2_continue_rl/
            qwen2.5-1.5b__quad-a0.5/
            qwen2.5-3b__quad-a0.5/
            qwen3-4b-base__quad-a0.5/
        hint_reference_sft/
            qwen2.5-1.5b/
            qwen2.5-3b/
            qwen3-4b-base/
            qwen3-4b/
        hint_reference_rl/
            qwen2.5-1.5b/
            qwen2.5-3b/
            qwen3-4b-base/
            qwen3-4b/
        method_a_predictors/       # SFT only, warm-started from hint_reference_rl
            qwen2.5-1.5b/
            qwen2.5-3b/
            qwen3-4b-base/
            qwen3-4b/
        method_c_predictors_sft/   # SFT warm-start for the method_c verifier
            qwen2.5-1.5b/
            qwen2.5-3b/
            qwen3-4b-base/
            qwen3-4b/
        method_c_rl/               # RL-trained method_c verifier
            qwen2.5-1.5b/
            qwen2.5-3b/
            qwen3-4b-base/
            qwen3-4b/
```

`hint_reference` is the fixed-hint solver shared by Method A and C, trained the ordinary SFT+RL way. `method_a` and `method_c` are their respective verifiers (`method_a` predicts "can this be solved given the hints so far?", `method_c` checks a candidate solution): `method_a` is SFT-only, warm-started from `hint_reference_rl` and landing straight in `models/{models_name}/method_a_predictors/`; `method_c` also gets an RL stage on top of its SFT warm-start (`models/{models_name}/method_c_predictors_sft/` -> `models/{models_name}/method_c_rl/`, the latter auto-derived like any other method).

Names come from the method's config filename, so `no_hint_reference.yaml` produces `data/{data_name}/problems_with_format/sft_train__no_hint_reference.json` and `models/{models_name}/no_hint_reference_sft/`.

`--run-id` names the run directory verbatim and is **required** wherever a model path is derived. A run is `{model_slug}` or `{model_slug}__{desc}`, where `{desc}` marks a deviation from the default recipe — so a default run is the bare slug (`qwen2.5-1.5b`) and only the varying part is named (`qwen2.5-1.5b__quad-a0.5`, `qwen3-4b-base__s2`). Nothing is inferred from the base checkpoint; a name guessed in code would only drift from the convention.

## Repository layout

```
pipeline/
├── __main__.py              # CLI entrypoint
├── commands/                # data, inference, training
├── configs/methods/{task}/  # method configs
├── core/                    # io, generator (vLLM), method paths
└── tasks/{task}/            # task class + prompt templates
verl/                        # modified verl trainer + reward functions
```

## Adding a task

1. Create `pipeline/tasks/{task}/` with a class extending `BaseTask`, implementing `create_primitives`, `format_prompt`, and `check_correctness`.
2. Override `SPLITS` if the default split layout does not suit the data.
3. Add templates under `pipeline/tasks/{task}/templates/{variant}/`.
4. Add method configs under `pipeline/configs/methods/{task}/`.
5. Register the class in `pipeline/tasks/__init__.py`.
