#!/bin/bash
set -e

# Kullanım:
#   bash scripts/training/esc50.sh coop
#   bash scripts/training/esc50.sh coop --use_zebra
#   bash scripts/training/esc50.sh cocoop --use_zebra
#
# İsteğe bağlı ortam değişkenleri:
#   DATASET_ROOT=./data  MODEL_DIR=./checkpoints  N_EPOCHS=50  SEEDS="0"

DATASET="ESC50"
METHOD=$1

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
N_EPOCHS="${N_EPOCHS:-50}"
SEEDS="${SEEDS:-0}"

if [ ! -f "$DATASET_ROOT/train.csv" ] || [ ! -f "$DATASET_ROOT/test.csv" ]; then
    echo "[HATA] $DATASET_ROOT altında train.csv / test.csv bulunamadı."
    echo "Önce çalıştırın: python scripts/prepare_esc50.py --download --output_dir $DATASET_ROOT"
    exit 1
fi

mkdir -p "$MODEL_DIR"

if [ "$METHOD" = "coop" ] || [ "$METHOD" = "cocoop" ]; then
    CTX_DIM=512
else
    CTX_DIM=1024
fi

for SEED in $SEEDS; do
    echo "Eğitim başlatılıyor: DATASET=$DATASET | METHOD=$METHOD | USE_ZEBRA=${USE_ZEBRA:-OFF} | SEED=$SEED | EPOCHS=$N_EPOCHS"
    python main.py \
        --method_name "$METHOD" \
        $USE_ZEBRA \
        --dataset_root "$DATASET_ROOT" \
        --n_epochs "$N_EPOCHS" \
        --freq_test_model 10 \
        --ctx_dim "$CTX_DIM" \
        --batch_size 16 \
        --lr 0.05 \
        --seed "$SEED" \
        --exp_name "$DATASET" \
        --eval_dataset "$DATASET" \
        --num_shots 16 \
        --save_model \
        --save_model_path "$MODEL_DIR" \
        --do_logging
done
