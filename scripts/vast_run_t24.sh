#!/usr/bin/env bash
# T24 — thử ba cách chống nhiễu nhãn trên Dense ngành CafeBERT cắt đoạn, 5 seed, trên vast (đợt 29).
# Nhãn và dữ liệu không đổi (tác giả, 2026-11-26); chỉ đổi mục tiêu của loss.
#
#   bash scripts/vast_run_t24.sh
#
# base : cấu hình T23 (CE + cw effective 0,999 + ls 0,05) chạy lại trên cùng máy để so cùng máy
# soft : base + --soft-labels (phân bố nhãn của nhóm cùng ba cột trên train)
# sce  : --loss sce (α 0,1, β 1, A −4) + cw;   gce : --loss gce (q 0,7) + cw
# Luật chọn, đặt trước khi đọc số: thắng base ≥ 0,01 F1-macro trung bình 5 seed trên dev.
# Không đọc test.
set -eo pipefail
cd /workspace/vietjobs
export PYTHONPATH=src VIETJOBS_SPLITS=splits-sal17-11c
PY=${PY:-/venv/main/bin/python}
mkdir -p logs artifacts
LOG=logs/t24.txt
say() { echo "[$(date -u +%H:%M)] $*" | tee -a $LOG; }

E=cafebert; L=512
COMMON="--task category --encoder $E --max-len $L --head dense --chunked --last4 --family masked
  --lr 3e-4 --weight-decay 0.01 --dropout 0.3 --epochs 80 --patience 12 --device cpu
  --class-weight --cw-mode effective --cw-beta 0.999"

say "ENCODE pooled last4 masked chunked $E"
$PY -m vietjobs.dl.encode --task salary --splits train dev --encoder $E --max-len $L \
  --batch 32 --last4 --chunked --device cuda 2>&1 | tail -3 | tee -a $LOG

for s in 42 43 44 45 46; do
  for v in base soft sce gce; do
    rid=dl-cat-$E-dense-sal17chunk-t24$v-s$s
    [ -f artifacts/$rid/metrics.json ] && { say "BO QUA $rid"; continue; }
    case $v in
      base) X="--label-smoothing 0.05" ;;
      soft) X="--label-smoothing 0.05 --soft-labels" ;;
      sce)  X="--loss sce" ;;
      gce)  X="--loss gce" ;;
    esac
    say "TRAIN $rid"
    $PY -m vietjobs.dl.train_dl $COMMON $X --seed $s --run-id $rid 2>&1 \
      | tee logs/$rid.txt | grep -aE "^\[dl-|Error|Traceback" | tee -a $LOG || true
    [ -f artifacts/$rid/metrics.json ] || { say "LOI $rid"; exit 1; }
  done
done
say "=== XONG T24 ==="
