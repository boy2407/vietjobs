#!/usr/bin/env bash
# Đợt 31 — T32: MTL RNN cắt đoạn h256 / conv 64 cho 4 encoder trên splits-sal17-11c (chẩn đoán).
# Sheet: tasks/T32-mtl-rnn-h256-4enc.md. Giống hệt run h100 `dl-mtl-{enc}-rnn-sal17chunk-s42`
# (giai đoạn rnn của vast_run_t23.sh), chỉ đổi --hidden 100→256, --conv-channels 50→64.
#
#   bash scripts/vast_run_t32.sh                    # phobert xlmr visobert bamibert, theo thứ tự
#   bash scripts/vast_run_t32.sh xlmr bamibert      # chỉ các encoder nêu tên
#
# Mỗi encoder: encode cache token cắt đoạn (train + dev) → train MTL RNN → chấm ext37k (cổng dev trước)
# → dev bỏ 8 trường → xoá cache token của encoder đó (artifacts/embeddings và $TMP).
# Chạy lại cùng lệnh là chạy tiếp: run có metrics.json thì bỏ qua train; train dùng --resume.
# Không đọc test: chấm test là bước riêng, tác giả gõ lệnh (Rule 5).
set -eo pipefail
cd /workspace/vietjobs
export PYTHONPATH=src VIETJOBS_SPLITS=splits-sal17-11c
PY=${PY:-/venv/main/bin/python}
TMP=${TMP:-/workspace/tmp32}
mkdir -p logs artifacts $TMP
LOG=${LOG:-logs/t32.txt}
say() { echo "[$(date -u +%H:%M)] $*" | tee -a $LOG; }

COMMON="--last4 --lr 3e-4 --weight-decay 0.01 --dropout 0.3 --epochs 80 --patience 12"
MTL="--class-weight --cw-mode effective --cw-beta 0.999 --label-smoothing 0.05 --beta-sal 0.1 --alpha-sal 5.0"
RNN="--hidden 256 --conv-channels 64"
ENCS=${*:-phobert xlmr visobert bamibert}

free_gb=$(df -BG --output=avail artifacts 2>/dev/null | tail -1 | tr -dc 0-9)
[ "${free_gb:-0}" -ge 70 ] || { say "DUNG: chi con ${free_gb} GB trong o chua artifacts/ (can >= 70)"; exit 1; }

len() { case $1 in phobert) echo 256 ;; bamibert) echo 1024 ;; *) echo 512 ;; esac; }
bs()  { case $1 in phobert) echo 64 ;; bamibert) echo 16 ;; *) echo 32 ;; esac; }

run_enc() {
  local e=$1 L=$(len $1) rid=dl-mtl-$1-rnn-sal17chunk-h256-s42
  if [ -f artifacts/$rid/metrics.json ]; then
    say "BO QUA train $rid (da co metrics.json)"
  else
    say "ENCODE token last4 masked chunked $e ($(df -h artifacts | tail -1 | awk '{print $4}') trong)"
    $PY -m vietjobs.dl.encode --task salary --splits train dev --encoder $e --max-len $L \
      --batch $(bs $e) --last4 --pooling none --chunked --device cuda 2>&1 | tee logs/t32-encode-tok-$e.txt
    say "TRAIN $rid"
    $PY -m vietjobs.dl.train_mtl --encoder $e --max-len $L --head rnn --chunked \
      $COMMON $MTL $RNN --device cuda --seed 42 --run-id $rid --resume 2>&1 \
      | tee -a logs/$rid.txt | grep -aE "^\[dl-|Error|Traceback" || true
    [ -f artifacts/$rid/metrics.json ] || { say "LOI $rid: khong co metrics.json"; exit 1; }
  fi
  if [ -f artifacts/$rid/external_37k/metrics.json ]; then
    say "BO QUA ext37k $rid (da co)"
  else
    say "EXT37K $rid"
    $PY scripts/t30_ext37k.py --tmp $TMP $rid 2>&1 | tee -a ${LOG%.txt}-ext.txt | grep -aE "DEV|EXT|Error" || true
  fi
  if grep -q "^$rid dev3cot" ${LOG%.txt}-dev3cot.txt 2>/dev/null; then
    say "BO QUA dev3cot $rid (da co)"
  else
    say "DEV3COT $rid"
    $PY scripts/t30_dev_3cot.py --tmp $TMP $rid 2>&1 | tee -a ${LOG%.txt}-dev3cot.txt | grep -aE "^dl-|Error" || true
  fi
  # Cache token của encoder này: train/dev trong artifacts/embeddings, dev/dev3cot/ext37k trong $TMP.
  # Lọc theo tên encoder: ViSoBERT và XLM-R cùng len512, chạy song song trên hai GPU.
  # PhoBERT là encoder mặc định, tên cache không có tiền tố.
  local pre=$e-; [ $e = phobert ] && pre=
  find artifacts/embeddings -name "${pre}*masked-len${L}-last4-chunk-tok.f16.npy" -delete
  find artifacts/embeddings -name "${pre}*masked-len${L}-last4-chunk-off.npy" -delete
  rm -f $TMP/$e-*-tok.npy $TMP/$e-*-off.npy
  say "XONG $e"
}

for e in $ENCS; do run_enc $e; done
say "=== XONG T32: $ENCS ==="
