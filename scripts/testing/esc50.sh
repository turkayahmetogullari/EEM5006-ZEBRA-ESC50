#!/bin/bash
set -e

# Kullanım:
#   bash scripts/testing/esc50.sh zeroshot base
#   bash scripts/testing/esc50.sh zeroshot novel --use_zebra
#   bash scripts/testing/esc50.sh coop base
#   bash scripts/testing/esc50.sh coop novel --use_zebra
#   bash scripts/testing/esc50.sh coop all --use_zebra
#
# İsteğe bağlı ortam değişkenleri:
#   DATASET_ROOT=./data  MODEL_DIR=./checkpoints  SEEDS="0"

DATASET="ESC50"
METHOD=$1
EVAL_TYPE=${2:-"novel"}

if [ "$EVAL_TYPE" != "base" ] && [ "$EVAL_TYPE" != "novel" ] && [ "$EVAL_TYPE" != "all" ]; then
    echo "Geçersiz EVAL_TYPE=$EVAL_TYPE. Seçenekler: 'base', 'novel', 'all'"
    exit 1
fi

if [ "$METHOD" != "zeroshot" ] && [ "$METHOD" != "coop" ] && [ "$METHOD" != "cocoop" ]; then
    echo "Geçersiz METHOD=$METHOD. Seçenekler: ['zeroshot', 'coop', 'cocoop']"
    exit 1
fi

USE_ZEBRA=""
for arg in "$@"; do
    if [ "$arg" = "--use_zebra" ]; then
        USE_ZEBRA="--use_zebra"
        break
    fi
done

DATASET_ROOT="${DATASET_ROOT:-./data}"
MODEL_DIR="${MODEL_DIR:-./checkpoints}"
SEEDS="${SEEDS:-0}"

if [ ! -f "$DATASET_ROOT/test.csv" ]; then
    echo "[HATA] $DATASET_ROOT altında test.csv bulunamadı."
    exit 1
fi

if [ "$METHOD" = "coop" ] || [ "$METHOD" = "cocoop" ]; then
    CTX_DIM=512
else
    CTX_DIM=1024
fi

for SEED in $SEEDS; do
    if [ -n "$USE_ZEBRA" ]; then
        MODEL_PATH="$MODEL_DIR/$METHOD/$DATASET-SEED$SEED-ZEBRA.pth"
    else
        MODEL_PATH="$MODEL_DIR/$METHOD/$DATASET-SEED$SEED.pth"
    fi

    echo "Değerlendirme: DATASET=$DATASET | METHOD=$METHOD | SPLIT=$EVAL_TYPE | USE_ZEBRA=${USE_ZEBRA:-OFF} | SEED=$SEED"
    python main.py \
        --method_name "$METHOD" \
        $USE_ZEBRA \
        --dataset_root "$DATASET_ROOT" \
        --n_epochs 50 \
        --freq_test_model 10 \
        --ctx_dim "$CTX_DIM" \
        --batch_size 16 \
        --lr 0.05 \
        --seed "$SEED" \
        --exp_name "$DATASET" \
        --eval_dataset "$DATASET" \
        --num_shots 16 \
        --eval_only \
        --eval_type "$EVAL_TYPE" \
        --load_model_abs_path "$MODEL_PATH" \
        --do_logging
done
