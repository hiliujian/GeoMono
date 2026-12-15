#!/usr/bin/env bash
# Usage: bash run_train.sh [tag] [GPU index|auto]
# Prepare GCDID masks offline, then train with single-frame GCIDC.
set -euo pipefail
PROJECT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT"
export PYTHONDONTWRITEBYTECODE=1
TAG="${1:-GeoMono_GCDID_GCIDC_$(date +%Y%m%d_%H%M%S)}"
GPU="${2:-auto}"
DATASET="${DATASET:-kitti}"
SPLIT=eigen_zhou
DEFAULT_WIDTH=640
DEFAULT_HEIGHT=192
DEFAULT_EPOCHS=20
DEFAULT_RATE=0.0001
ROAD_NAME=GCIDC_roads
if [[ "$DATASET" == cityscapes ]]; then
  SPLIT=cityscapes
  DEFAULT_WIDTH=512
  DEFAULT_RATE=0.00005
  ROAD_NAME=GCIDC_roads_cityscapes
fi
HEIGHT="${HEIGHT:-$DEFAULT_HEIGHT}"; WIDTH="${WIDTH:-$DEFAULT_WIDTH}"
CACHE="${GCDID_CACHE:-$(python3 gcdid/temporal.py "$HEIGHT" "$WIDTH" "$SPLIT")}"
CACHE="$(python3 -c 'import sys; from gcdid.temporal import output_path; print(output_path(sys.argv[1]))' "$CACHE")"
DATA="${GCDID_DATA:-$PROJECT/data/$DATASET}"
LOG_DIR="$(python3 -c 'import sys; from options import resolve_log_dir, validate_model_name; validate_model_name(sys.argv[2]); print(resolve_log_dir(sys.argv[1]))' "${LOG_DIR:-$PROJECT/tmp}" "$TAG")"
CANDIDATES="${GCDID_CANDIDATES:-$PROJECT/candidates/${DATASET}_dynamic_mask}"
ROAD_MASKS="${GCDID_ROAD_MASKS:-$PROJECT/data/road_masks}"
ROAD_CACHE="${GCIDC_ROAD_CACHE:-$PROJECT/tmp/cache/geometry/${ROAD_NAME}_${HEIGHT}x${WIDTH}}"
ROAD_CACHE="$(python3 -c 'import sys; from gcdid.temporal import output_path; print(output_path(sys.argv[1]))' "$ROAD_CACHE")"
if [[ "$GPU" == auto ]]; then
  GPU="$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | sort -t, -k2,2nr | awk -F, 'NR == 1 {gsub(/[[:space:]]/, "", $1); print $1}')"
fi
CITY_PREPARE=()
if [[ "$DATASET" == cityscapes ]]; then
  ROAD_MASKS="${GCDID_ROAD_MASKS:-$PROJECT/data/cityscapes_road_masks}"
  CITY_INPUTS="$PROJECT/tmp/cache/cityscapes"
  CITY_PREPARE=("$PROJECT/.venv_flow/bin/python" -u -m gcdid.cityscapes
    --data "$DATA" --candidates "$CANDIDATES" --road-masks "$ROAD_MASKS" --output "$CITY_INPUTS")
  DATA="$CITY_INPUTS/images"
  CANDIDATES="$CITY_INPUTS/instances"
  ROAD_MASKS="$CITY_INPUTS/semantics"
fi
PREPARE=("$PROJECT/.venv_flow/bin/python" -u gcdid/precompute.py
  --data "$DATA" --candidates "$CANDIDATES" --road-masks "$ROAD_MASKS" --split "$SPLIT"
  --height "$HEIGHT" --width "$WIDTH" --cache "$CACHE" --gcidc-road-cache "$ROAD_CACHE"
  --gpu "$GPU")
read -r -a EXTRA_FLAGS <<< "${EXTRA:-}"
BATCH_FLAGS=()
if [[ -n "${BATCH:-}" ]]; then BATCH_FLAGS=(--batch_size "$BATCH"); fi
TRAIN=("$PROJECT/.venv_train/bin/python" -u -c 'from trainer import run_training; run_training()'
  --data_path "$DATA" --log_dir "$LOG_DIR" --model_name "$TAG"
  --split "$SPLIT" --dataset "$DATASET" --height "$HEIGHT" --width "$WIDTH"
  "${BATCH_FLAGS[@]}" --num_epochs "${EPOCHS:-$DEFAULT_EPOCHS}" --num_workers "${WORKERS:-8}"
  --weights_init pretrained --learning_rate "${LEARNING_RATE:-$DEFAULT_RATE}"
  --frame_ids 0 -1 1 --scales 0 --post_process --no_eval --gcdid_cache "$CACHE"
  --gcidc_road_cache "$ROAD_CACHE"
  "${EXTRA_FLAGS[@]}")
echo "tag=$TAG GPU=$GPU cache=$CACHE"
if [[ "${DRYRUN:-0}" == 1 ]]; then
  if [[ "$DATASET" == cityscapes ]]; then printf '%q ' "${CITY_PREPARE[@]}"; echo; fi
  printf '%q ' "${PREPARE[@]}"; echo
  printf '%q ' "${TRAIN[@]}"; echo
  exit 0
fi
if [[ ! -x .venv_train/bin/python || ! -x .venv_flow/bin/python ]]; then bash setup_env.sh; fi
mkdir -p "$LOG_DIR"
mkdir -p "$PROJECT/tmp/runtime"
export TMPDIR="$PROJECT/tmp/runtime" TORCH_HOME="$PROJECT/tmp/cache/torch"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
# Avoid costly NumPy huge-page compaction on this shared training machine.
export NUMPY_MADVISE_HUGEPAGE=0
export CUDA_VISIBLE_DEVICES="$GPU"
if [[ "$DATASET" == cityscapes ]]; then
  "${CITY_PREPARE[@]}" 2>&1 | tee "$LOG_DIR/${TAG}_inputs.log"
fi
"${PREPARE[@]}" 2>&1 | tee "$LOG_DIR/${TAG}_prepare.log"
export PYTHONHASHSEED=3407
export PYTHONPATH="$PROJECT/_shims:$PROJECT"
"${TRAIN[@]}" 2>&1 | tee "$LOG_DIR/${TAG}_$(date +%Y%m%d_%H%M%S).log"
