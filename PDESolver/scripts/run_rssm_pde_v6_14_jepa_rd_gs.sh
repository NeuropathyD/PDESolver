#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

# Larger-scale JEPA-style embedding reconstruction for RD and GS.
# Full data, 100 epochs, and the stability parameters already validated in v6.13.
root="${OUTPUT_ROOT:-results/rssm_pde_v6_14_jepa_rd_gs/jepa_e100_s42_$(date +%Y%m%d_%H%M%S)}"
for dataset in rd gs; do
  if [[ "$dataset" == rd ]]; then
    lr=2e-4; align=1e-3; short=0.25; long=0.02
  else
    lr=1e-4; align=1e-4; short=0.10; long=0.01
  fi
  DATASET="$dataset" OUTPUT_BASE="$root/$dataset" NUM_EPOCHS="${NUM_EPOCHS:-100}" \
    TRAIN_SCRIPT=scripts/train_rssm_pde_v6_14_jepa.py \
    LEARNING_RATE="$lr" WEIGHT_DECAY=0.01 LATENT_ALIGN_WEIGHT="$align" \
    LATENT_ALIGN_WARMUP_EPOCHS=20 LATENT_ALIGN_START_WEIGHT=0 \
    SHORT_ROLLOUT_WEIGHT="$short" LONG_ROLLOUT_WEIGHT="$long" \
    EXTRA_ARGS_STRING='--embedding-weight 1.0 --embedding-ema 0.996 --embedding-recon-weight 0.05' \
    DRY_RUN="${DRY_RUN:-0}" bash scripts/run_rssm_pde_v6_13_curriculum_multidata100.sh
done
