#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
PYTHON_BIN="${PYTHON_BIN:-/home/b417-5090/miniconda3-py39/envs/fhh-env/bin/python}"
NUM_EPOCHS="${NUM_EPOCHS:-100}"
if [[ ! "${NUM_EPOCHS}" =~ ^[1-9][0-9]*$ ]]; then
  echo "NUM_EPOCHS must be a positive integer" >&2
  exit 2
fi
DATASET="${DATASET:-swe}"
extra=()
case "$DATASET" in
  swe)
    kind=pdebench_h5; data='../data/2D/shallow-water/2D_rdb_NA_NA.h5'; seq=101; batch=8; norm=800
    cache=results/normalization_cache/swe_v6_5_chunk3_seq101_n800.json
    dt=.01; dx=.0390625 ;;
  rd)
    kind=pdebench_h5; data='../data/2D/diffusion-reaction/2D_diff-react_NA_NA.h5'; seq=101; batch=8; norm=800
    cache=results/normalization_cache/rd_v6_5_chunk3_seq101_n800.json
    dt=.05; dx=.015625 ;;
  ns1e3)
    kind=fno_ns_mat; data=data/fno_ns_mat/ns_V1e-3_N5000_T50.mat; seq=21; batch=32; norm=1000
    cache=results/normalization_cache/ns1e3seq21_v6_5_chunk3_seq21_n1000.json
    dt=1; dx=.015625
    extra=(--fno-ns-train-sequence-stride 50 --fno-ns-eval-sequence-stride 50) ;;
  gs)
    kind=enma_h5; data=data/enma; seq=20; batch=32; norm=12000
    cache=results/normalization_cache/gs_v6_5_chunk3_fulltraj_seq20_n12000.json
    dt=1; dx=1
    extra=(--enma-h5-dataset gray_scott --enma-train-sequence-stride 20 --enma-eval-sequence-stride 20) ;;
  *) echo "Unknown DATASET: $DATASET" >&2; exit 2 ;;
esac
horizon=$(( (seq + 2) / 3 - 1 ))
RUN_TAG="${RUN_TAG:-${DATASET}_curriculum_e100_s42_$(date +%Y%m%d_%H%M%S)}"
OUTPUT_BASE="${OUTPUT_BASE:-results/rssm_pde_v6_13_multidata/${RUN_TAG}}"
DATA_PATH="$data"
NORMALIZATION_CACHE_PATH="$cache"
TRAIN_SCRIPT="${TRAIN_SCRIPT:-scripts/train_rssm_pde_v6_13.py}"
EXTRA_ARGS=()
if [[ -n "${EXTRA_ARGS_STRING:-}" ]]; then
  read -r -a EXTRA_ARGS <<< "${EXTRA_ARGS_STRING}"
fi
DRY_RUN="${DRY_RUN:-0}"
if [[ -e "${OUTPUT_BASE}" ]]; then
  echo "Output already exists: ${OUTPUT_BASE}; choose a new RUN_TAG." >&2
  exit 2
fi
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export MPLCONFIGDIR=/tmp/rssm-pde-v612-matplotlib
# One frozen 100-epoch run; reuse historical baselines.
# Complete the cosine decay within NUM_EPOCHS epochs.
# Select by fixed 16-case autonomous validation; preserve last separately.
args=("${TRAIN_SCRIPT}" --variant short_long
    --dataset "$kind" --data-root "${DATA_PATH}"
    --device "${DEVICE:-cuda}" --seq-len "$seq" --state-window 3
    --rollout-context 1 --rollout-steps "$horizon" --train-rollout-context 1 --train-rollout-steps "$horizon"
    --batch-size "$batch" --num-epochs "${NUM_EPOCHS}" --grad-accum-steps 1 --learning-rate "${LEARNING_RATE:-1e-3}" --weight-decay "${WEIGHT_DECAY:-0}"
    --hidden-dim 40 --latent-channels 16 --decoder-dim 32 --fno-modes 8 --fno-modes1 8 --fno-modes2 8 --fno-layers 3
    --latent-integrator rk2 --latent-dt 1.0 --latent-substeps 4
    --attention-depth 1 --attention-heads 4 --memory-channels 64 --memory-grid 8
    --memory-attention-heads 4 --memory-attention-dim 64 --memory-fusion-scale 1.0
    --memory-output-init zero
    --recon-weight 0.2 --prior-recon-weight 0 --prior-rollout-weight 1
    --latent-align-weight "${LATENT_ALIGN_WEIGHT:-0.01}" --dyn-align-weight 1 --rep-align-weight 0.1
    --kl-weight 0 --dyn-kl-weight 0 --rep-kl-weight 0
    --lowpass-modes1 8 --lowpass-modes2 8 --lowpass-loss-weight 0.01
    --detail-mag-weight 1e-4 --gate-sparsity-weight 0 --detail-alpha 1 --gate-detail-init 0.2
    --physics-dt "$dt" --physics-dx "$dx" --physics-dy "$dx"
    --normalize --normalization-max-samples "$norm"
    --normalization-cache-path "${NORMALIZATION_CACHE_PATH}"
    --num-workers 0 --patience "${NUM_EPOCHS}" --seed 42 --max-train-samples 0
    --max-val-samples 0 --max-test-samples 0
    --lr-schedule-epochs "${NUM_EPOCHS}" --validation-rollout-samples 16 --checkpoint-selection open_loop_full_relative_l2
    --long-rollout-mode curriculum --long-rollout-weight "${LONG_ROLLOUT_WEIGHT:-0.05}" --short-rollout-blocks 6 --short-rollout-stride 3 --short-rollout-weight "${SHORT_ROLLOUT_WEIGHT:-0.5}"
    --latent-align-warmup-epochs "${LATENT_ALIGN_WARMUP_EPOCHS:-0}" --latent-align-start-weight "${LATENT_ALIGN_START_WEIGHT:-0}"
    "${extra[@]}" "${EXTRA_ARGS[@]}" --save-last-checkpoint --output-root "${OUTPUT_BASE}/train")
"${PYTHON_BIN}" "${args[@]}" --check-config > /dev/null
if [[ "${DRY_RUN}" == 1 ]]; then
  printf '%q ' "${PYTHON_BIN}" -u "${args[@]}"
  printf '\n'
  exit 0
fi
mkdir -p "${OUTPUT_BASE}"
"${PYTHON_BIN}" "${args[@]}" --check-config > "${OUTPUT_BASE}/planned_config.json"
cp "${NORMALIZATION_CACHE_PATH}" "${OUTPUT_BASE}/normalization_source.json"
printf '%q ' "${PYTHON_BIN}" -u "${args[@]}" > "${OUTPUT_BASE}/command.txt"
printf '\n' >> "${OUTPUT_BASE}/command.txt"
"${PYTHON_BIN}" -u "${args[@]}" 2>&1 | tee "${OUTPUT_BASE}/train.log"
"${PYTHON_BIN}" scripts/report_rssm_pde_v6_13.py --run-root "${OUTPUT_BASE}"
