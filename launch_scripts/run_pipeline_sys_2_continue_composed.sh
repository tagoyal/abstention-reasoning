#!/bin/bash
# Full composed sys_2_continue (sys_2_continue_composed) pipeline: K problems per datapoint,
# answered in <answer_i> tags; mid-thought the model may write <request>i</request> to get
# subpart i's complete solution (once per subpart). math, countdown and leetcode.
#   create_prompts -> sft_generate -> train_sft -> train_rl -> evaluate
# train_sft starts from a trained RL model (INIT_METHOD/INIT_RUN_ID), by default the
# composed no_hint_reference baseline, as run_pipeline_sys_2_continue.sh starts from no_hint_reference.
#
# Usage: bash run_pipeline_sys_2_continue_composed.sh KEY=VALUE ...
#   e.g. bash run_pipeline_sys_2_continue_composed.sh TASK=math MODEL=qwen3-4b \
#          HF_MODEL=Qwen/Qwen3-4B DATA_NAME=math_o2 INIT_RUN_ID=12_20-no_hint_reference_composed-qwen3-4b-k2-stitched-mean \
#          GPUS=2 PIPELINE=create_prompts,sft_generate,train_sft,train_rl,evaluate
# All arguments are named; keys are case-insensitive. Required:
#   TASK=NAME                math, countdown or leetcode
#   MODEL=SHORT_NAME         model short name used in run IDs (e.g. qwen3-4b)
#   HF_MODEL=HF_ID           Hugging Face base model (recorded in the banner only)
#   DATA_NAME=NAME           data/models namespace (e.g. math_o2)
# Required with train_sft:
#   INIT_RUN_ID=ID           INIT_METHOD RL run folder train_sft starts from, i.e.
#                            models/<DATA_NAME>/<INIT_METHOD>_rl/<INIT_RUN_ID>/model
#   INIT_METHOD=NAME         method of the INIT_RUN_ID run (default: no_hint_reference_composed;
#                            no_hint_reference for the single-problem baseline)
# Optional:
#   PIPELINE=STEP[,STEP...]  steps to run (default: train_rl). They always run in pipeline
#                            order: create_prompts, sft_generate, train_sft, train_rl, evaluate.
#   COMPOSE_K=K              problems per datapoint (default: 2)
#   GEN_MODEL=HF_ID          model that writes the SFT data (default: Qwen/Qwen3-14B)
#   GPUS=N                   data-parallel size for sft_generate and evaluate (default: 1)
#   HINT_MIX=SPEC            sft_generate share of examples per hint count, keys 0..K
#                            (default for K=2: 0:0.4,1:0.3,2:0.3; required for other K)
#   MAX_NEW_TOKENS=N         sft_generate budget of GEN_MODEL's own tokens (default: 2048*K)
#   SFT_MAX_LENGTH=N         train_sft --max-length, prompt + response with hint text (default: 8192)
#   COMPOSE_AGGREGATE=AGG    RL reward over subparts: mean (partial credit) or min (all K
#                            correct) (default: mean, as the other composed methods)
#   HINT_PENALTY_SHAPE=S     linear or quadratic (default: linear)
#   HINT_PENALTY=X           per-hint cost (default: 0.1)
#   ALPHA=X                  hint_penalty_alpha, scales the shape cost (default: 1)
#   BASE=X                   hint_penalty_base, fixed cost once any hint is used (default: 0)
#                            The hint cost is charged on the rollout's total hint count
#                            (verl/recipe/shared/composed_reward.py).
#   TOTAL_STEPS=N            train_rl steps (default: 400)
#   EVAL_SPLIT=NAME          prompts split evaluate runs on (default: eval)
#   RUN_ID_SFT=ID            SFT run folder and wandb name that train_sft writes and train_rl
#                            starts from (default: MM_DD-sys_2_continue_composed-<MODEL>-k<K>, today's date)
#   RUN_ID_RL=ID             RL run folder and wandb name that train_rl writes and evaluate reads
#                            (default: MM_DD-sys_2_continue_composed-<MODEL>-k<K>-<shape>-p<HINT_PENALTY>
#                            -a<ALPHA>_b<BASE>-<COMPOSE_AGGREGATE>, today's date)
# RL lengths come from the method (verl/recipe/methods/sys_2_continue.py): think_budget
# 2048*K of the model's own tokens, response (2048 + 2048 hint text)*K; evaluate reads them
# from the saved training config.
# For train_rl alone, pass RUN_ID_SFT unless the SFT run is from today; for evaluate
# alone, pass RUN_ID_RL with the existing RL folder name.

set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/lib/method_paths.sh"

usage() { sed -n '2,52p' "$0" >&2; exit 1; }

TASK=""
MODEL=""
HF_MODEL=""
DATA_NAME=""
INIT_RUN_ID=""
INIT_METHOD=no_hint_reference_composed
PIPELINE="train_rl"
COMPOSE_K=2
GEN_MODEL="Qwen/Qwen3-14B"
GPUS=1
HINT_MIX=""
MAX_NEW_TOKENS=""
SFT_MAX_LENGTH=8192
COMPOSE_AGGREGATE=mean
HINT_PENALTY_SHAPE=linear
HINT_PENALTY=0.1
ALPHA=1
BASE=0
TOTAL_STEPS=400
EVAL_SPLIT=eval
RUN_ID_SFT=""
RUN_ID_RL=""
for arg in "$@"; do
  if [[ "${arg}" != *=* ]]; then
    echo "Expected KEY=VALUE, got: ${arg}" >&2
    usage
  fi
  key="${arg%%=*}"
  value="${arg#*=}"
  case "${key^^}" in
    TASK) TASK="${value}" ;;
    MODEL) MODEL="${value}" ;;
    HF_MODEL) HF_MODEL="${value}" ;;
    DATA_NAME) DATA_NAME="${value}" ;;
    INIT_RUN_ID) INIT_RUN_ID="${value}" ;;
    INIT_METHOD) INIT_METHOD="${value}" ;;
    PIPELINE) PIPELINE="${value}" ;;
    COMPOSE_K) COMPOSE_K="${value}" ;;
    GEN_MODEL) GEN_MODEL="${value}" ;;
    GPUS) GPUS="${value}" ;;
    HINT_MIX) HINT_MIX="${value}" ;;
    MAX_NEW_TOKENS) MAX_NEW_TOKENS="${value}" ;;
    SFT_MAX_LENGTH) SFT_MAX_LENGTH="${value}" ;;
    COMPOSE_AGGREGATE) COMPOSE_AGGREGATE="${value}" ;;
    HINT_PENALTY_SHAPE) HINT_PENALTY_SHAPE="${value}" ;;
    HINT_PENALTY) HINT_PENALTY="${value}" ;;
    ALPHA) ALPHA="${value}" ;;
    BASE) BASE="${value}" ;;
    TOTAL_STEPS) TOTAL_STEPS="${value}" ;;
    EVAL_SPLIT) EVAL_SPLIT="${value}" ;;
    RUN_ID_SFT) RUN_ID_SFT="${value}" ;;
    RUN_ID_RL) RUN_ID_RL="${value}" ;;
    *) echo "Unknown option: ${arg}" >&2; usage ;;
  esac
done
for required in TASK MODEL HF_MODEL DATA_NAME; do
  if [[ -z "${!required}" ]]; then
    echo "Missing required ${required}=..." >&2
    usage
  fi
done

METHOD="sys_2_continue_composed"
case "${TASK}" in
  math|countdown|leetcode) ;;
  *) echo "${METHOD} supports only math, countdown and leetcode (got: ${TASK})" >&2; exit 1 ;;
esac
case "${COMPOSE_AGGREGATE}" in
  mean|min) ;;
  *) echo "Unknown COMPOSE_AGGREGATE: ${COMPOSE_AGGREGATE} (expected mean or min)" >&2; exit 1 ;;
esac
case "${HINT_PENALTY_SHAPE}" in
  linear|quadratic) ;;
  *) echo "Unknown HINT_PENALTY_SHAPE: ${HINT_PENALTY_SHAPE} (expected linear or quadratic)" >&2; exit 1 ;;
esac

STEPS=(create_prompts sft_generate train_sft train_rl evaluate)
IFS=',' read -ra REQUESTED <<< "${PIPELINE}"
for step in "${REQUESTED[@]}"; do
  if [[ " ${STEPS[*]} " != *" ${step} "* ]]; then
    echo "Unknown pipeline step: ${step} (expected: ${STEPS[*]})" >&2
    exit 1
  fi
done
wants() { [[ ",${PIPELINE}," == *",$1,"* ]]; }

if [[ -z "${HINT_MIX}" ]]; then
  if [[ "${COMPOSE_K}" != 2 ]]; then
    echo "HINT_MIX=... (keys 0..${COMPOSE_K}) is required when COMPOSE_K != 2" >&2
    exit 1
  fi
  HINT_MIX="0:0.4,1:0.3,2:0.3"
fi
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-$((2048 * COMPOSE_K))}"
MAX_PROMPT_LENGTH=$((2048 * COMPOSE_K))

STRIP_THINK=""
if [[ "${MODEL,,}" == *qwen3* ]]; then
  STRIP_THINK="--strip-think-tokens"
fi

TODAY="$(date +%m_%d)"
RUN_ID_SFT="${RUN_ID_SFT:-${TODAY}-${METHOD}-${MODEL}-k${COMPOSE_K}}"
RUN_ID_RL="${RUN_ID_RL:-${TODAY}-${METHOD}-${MODEL}-k${COMPOSE_K}-${HINT_PENALTY_SHAPE}-p${HINT_PENALTY}-a${ALPHA}_b${BASE}-${COMPOSE_AGGREGATE}}"

GEN="$(gen_model_short "${GEN_MODEL}")"
SFT_DESC="k${COMPOSE_K}__hintmix-${GEN}"
DS_DIR="data/${DATA_NAME}/sft_datasets"
echo "=== ${METHOD} pipeline: ${PIPELINE} | task=${TASK} data=${DATA_NAME} model=${MODEL} (${HF_MODEL}) k=${COMPOSE_K}"
echo "=== SFT data: ${DS_DIR}/{sft_train,sft_val}__${METHOD}__${SFT_DESC}.json (GEN_MODEL=${GEN_MODEL})"

if wants train_sft; then
  if [[ -z "${INIT_RUN_ID}" ]]; then
    echo "train_sft needs INIT_RUN_ID=<${INIT_METHOD} RL run folder> under models/${DATA_NAME}/" >&2
    exit 1
  fi
  INIT_MODEL="$(method_model_path "${DATA_NAME}" "${INIT_METHOD}" rl "${INIT_RUN_ID}")"
  if [[ ! -e "${INIT_MODEL}" ]]; then
    echo "${INIT_METHOD} RL model not found: ${INIT_MODEL}" >&2
    exit 1
  fi
  echo "=== train_sft starts from ${INIT_MODEL}"
fi

if wants create_prompts; then
  python -m pipeline create_prompts --task "${TASK}" --method "${METHOD}" \
    --compose-k "${COMPOSE_K}" --split all --data-name "${DATA_NAME}"
fi

if wants sft_generate; then
  for SPLIT in sft_train sft_val; do
    # generate resumes from existing outputs, so remove them to regenerate from scratch
    PROBE="data/${DATA_NAME}/.scratch/${SPLIT}__${METHOD}__k${COMPOSE_K}__probe-${GEN}.json"
    OUT="$(method_artifact_path "${DS_DIR}" "${SPLIT}" "${METHOD}" "${SFT_DESC}" .json)"
    rm -f "${PROBE}" "${OUT}"

    # Same prompts with requests banned: all-K pass rate + per-subpart pass rates.
    python -m pipeline generate --task "${TASK}" --method "${METHOD}" \
      --compose-k "${COMPOSE_K}" --async \
      --model "${GEN_MODEL}" --split "${SPLIT}" --no-hints --num-samples 8 \
      --max-new-tokens "${MAX_NEW_TOKENS}" \
      --data-parallel-size "${GPUS}" \
      --data-name "${DATA_NAME}" --output "${PROBE}"

    # Forced <request>i</request> calls, hardest subparts first, scheduled from the probe.
    python -m pipeline generate --task "${TASK}" --method "${METHOD}" \
      --compose-k "${COMPOSE_K}" --async \
      --model "${GEN_MODEL}" --split "${SPLIT}" --max-hints "${COMPOSE_K}" \
      --hint-schedule "${PROBE}" --hint-mix "${HINT_MIX}" --target-correct-rate 0.5 \
      --max-new-tokens "${MAX_NEW_TOKENS}" \
      --data-parallel-size "${GPUS}" \
      --data-name "${DATA_NAME}" --output "${OUT}"
  done
fi

if wants train_sft; then
  python -m pipeline train_sft \
    --task "${TASK}" \
    --method "${METHOD}" \
    --compose-k "${COMPOSE_K}" \
    --run-id "${RUN_ID_SFT}" \
    --experiment-name "${RUN_ID_SFT}" \
    --base-model "${INIT_MODEL}" \
    --data-name "${DATA_NAME}" \
    --max-length "${SFT_MAX_LENGTH}" \
    --dataset "$(method_artifact_path "${DS_DIR}" sft_train "${METHOD}" "${SFT_DESC}" .json)" \
    --eval-dataset "$(method_artifact_path "${DS_DIR}" sft_val "${METHOD}" "${SFT_DESC}" .json)" \
    ${STRIP_THINK}
fi

if wants train_rl; then
  python -m pipeline train_rl \
    --task "${TASK}" \
    --method "${METHOD}" \
    --compose-k "${COMPOSE_K}" \
    --run-id "${RUN_ID_SFT}" \
    --experiment-name "${RUN_ID_RL}" \
    --sft-model "$(method_model_path "${DATA_NAME}" "${METHOD}" sft "${RUN_ID_SFT}")" \
    --data-name "${DATA_NAME}" \
    --total-steps "${TOTAL_STEPS}" \
    --max-prompt-length "${MAX_PROMPT_LENGTH}" \
    --overwrite \
    --test-freq 25 \
    --reward-kwargs compose_aggregate="${COMPOSE_AGGREGATE}" \
                    hint_penalty="${HINT_PENALTY}" hint_penalty_shape="${HINT_PENALTY_SHAPE}" \
                    hint_penalty_alpha="${ALPHA}" hint_penalty_base="${BASE}" \
    --override algorithm.norm_adv_by_std_in_grpo=False \
    --override trainer.val_before_train=True \
    --override actor_rollout_ref.rollout.val_kwargs.do_sample=True \
               actor_rollout_ref.rollout.val_kwargs.temperature=1 \
               actor_rollout_ref.rollout.val_kwargs.n=1 \
               data.filter_overlong_prompts=True \
               data.filter_overlong_prompts_workers=8
fi

if wants evaluate; then
  python -m pipeline evaluate \
    --task "${TASK}" \
    --method "${METHOD}" \
    --compose-k "${COMPOSE_K}" \
    --run-id "${RUN_ID_RL}" \
    --data-name "${DATA_NAME}" \
    --model rl \
    --data-parallel-size "${GPUS}" \
    --async \
    --num-samples 10 \
    --split "${EVAL_SPLIT}"
fi
