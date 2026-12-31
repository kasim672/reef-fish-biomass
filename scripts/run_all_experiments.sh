#!/usr/bin/env bash
# Run the registered experiments in order. Every step is skipped when its outputs are complete, so the
# script can be restarted after an interruption.
#
#   Step A (CPU): E1 to E3 cross-validation, intervals and importance, the Red Sea holdout, and the E4 grid
#                 prediction with the area of applicability  -> outputs/model_run/, summaries in results/e1_e4/
#   Step B (GPU): E5 detector training (resumes from last.pt), then one evaluation of best.pt on the test split
#                 -> outputs/detector/, results/detector/test_metrics.json
#
# Environment variables (all optional):
#   PYTHON            python interpreter (default: python)
#   RUN_MARKER_DIR    directory for marker files. When set: Step B waits for $WAIT_MARKER in it (checked every
#                     60 s, continues after $WAIT_MAX_S seconds), and $DONE_MARKER is created at the end.
#   WAIT_MARKER       default fish_gpu_done
#   DONE_MARKER       default reef_all_done
#   WAIT_MAX_S        default 10800 (3 hours)
#   GPU_LOCK          default /tmp/s2_gpu.lock
#   SMOKE=1           tiny fits, 2 detector steps and 8 evaluation images; everything under $SMOKE_DIR
#                     (default /tmp/reef_smoke); no waiting, no done marker. Smoke numbers are not results.
set -euo pipefail
ulimit -n "$(ulimit -Hn)" 2>/dev/null || true   # DataLoader workers pass tensors through file descriptors

cd "$(dirname "${BASH_SOURCE[0]}")/.."
PYTHON="${PYTHON:-python}"
GPU_LOCK="${GPU_LOCK:-/tmp/s2_gpu.lock}"
WAIT_MARKER="${WAIT_MARKER:-fish_gpu_done}"
DONE_MARKER="${DONE_MARKER:-reef_all_done}"
WAIT_MAX_S="${WAIT_MAX_S:-10800}"
SMOKE="${SMOKE:-0}"

if [[ "$SMOKE" == "1" ]]; then
  SMOKE_DIR="${SMOKE_DIR:-/tmp/reef_smoke}"
  OUT="$SMOKE_DIR/outputs"
  RES="$SMOKE_DIR/results"
  mkdir -p "$SMOKE_DIR"
  MODEL_CFG="$SMOKE_DIR/model.yaml"
  VIDEO_CFG="$SMOKE_DIR/video.yaml"
  "$PYTHON" - "$MODEL_CFG" "$VIDEO_CFG" <<'PY'
import sys
import yaml
m = yaml.safe_load(open("configs/model.yaml"))
m["models"]["rf"]["n_estimators"] = 20
m["models"]["hgb"]["max_iter"] = 20
m["bootstrap"]["n_boot"] = 20
m["importance"]["n_repeats"] = 2
m["cv"]["seeds"] = [0]
yaml.safe_dump(m, open(sys.argv[1], "w"))
v = yaml.safe_load(open("configs/video.yaml"))
v["train"]["epochs"] = 1
yaml.safe_dump(v, open(sys.argv[2], "w"))
PY
  MODELS=(glm_lognormal rf hgb)
  DET_EXTRA=(--max-steps 2)
  EVAL_EXTRA=(--max-images 8)
  RUN_MARKER_DIR=""
else
  OUT="outputs"
  RES="results"
  MODEL_CFG="configs/model.yaml"
  VIDEO_CFG="configs/video.yaml"
  MODELS=(glm_lognormal glm_gamma spline_glm hgb rf)
  DET_EXTRA=()
  EVAL_EXTRA=()
fi
RUN_MARKER_DIR="${RUN_MARKER_DIR:-}"
MODEL_RUN="$OUT/model_run"
DETECTOR="$OUT/detector"
LOGS="$OUT/logs"
E_RES="$RES/e1_e4"
D_RES="$RES/detector"
mkdir -p "$LOGS"

log() { printf '%s %s\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$*"; }

run_logged() {  # run_logged <logfile> <command...>: append output to the log and the terminal
  local f="$1"; shift
  "$@" 2>&1 | tee -a "$f"
}

# ---- Step A1: model fits (E1 to E3, Red Sea holdout, E4 grid prediction) ----
if [[ -f "$MODEL_RUN/run_metadata.json" && -f "$MODEL_RUN/grid_predictions.csv" && -f "$MODEL_RUN/red_sea_holdout.csv" ]]; then
  log "A1 skipped: $MODEL_RUN is complete"
else
  log "A1 start: model fits"
  run_logged "$LOGS/A1_fit_models.log" choom -n 900 -- "$PYTHON" scripts/fit_models.py \
    --config "$MODEL_CFG" --models "${MODELS[@]}" --out "$MODEL_RUN" \
    --red-sea-holdout --grid data/derived/grid_covariates.csv.gz
  log "A1 done"
fi

# ---- Step A2: small tables and figures (new files under results/) ----
if [[ -f "$E_RES/grid_summary.json" && -f "$E_RES/cv_rmse_by_scheme.png" ]]; then
  log "A2 skipped: $E_RES is complete"
else
  log "A2 start: summary tables and figures"
  run_logged "$LOGS/A2_summarise.log" "$PYTHON" scripts/summarise_run.py --run-dir "$MODEL_RUN" --out-dir "$E_RES"
  log "A2 done"
fi

# ---- Step B0: wait for the GPU to be free of the other project ----
if [[ -n "$RUN_MARKER_DIR" && ! -f "$RUN_MARKER_DIR/$WAIT_MARKER" ]]; then
  waited=0
  log "B0 waiting for $RUN_MARKER_DIR/$WAIT_MARKER (up to $WAIT_MAX_S s)"
  while [[ ! -f "$RUN_MARKER_DIR/$WAIT_MARKER" ]]; do
    if (( waited >= WAIT_MAX_S )); then
      log "B0 wait limit reached after $waited s, continuing"
      break
    fi
    sleep 60
    waited=$((waited + 60))
  done
fi

# ---- Step B1: detector training ----
EPOCHS="$("$PYTHON" -c "import yaml,sys; print(yaml.safe_load(open(sys.argv[1]))['train']['epochs'])" "$VIDEO_CFG")"
epochs_done() {
  "$PYTHON" -c "
import json, sys
from pathlib import Path
p = Path(sys.argv[1])
print(len(json.loads(p.read_text())) if p.exists() else 0)" "$DETECTOR/log.json"
}
if [[ "$(epochs_done)" -ge "$EPOCHS" && -f "$DETECTOR/best.pt" ]]; then
  log "B1 skipped: $EPOCHS epochs are logged in $DETECTOR/log.json"
else
  RESUME=()
  if [[ -f "$DETECTOR/last.pt" ]]; then RESUME=(--resume); log "B1 resuming from $DETECTOR/last.pt"; fi
  log "B1 start: detector training, $EPOCHS epochs"
  run_logged "$LOGS/B1_train_detector.log" flock -w 3600 "$GPU_LOCK" choom -n 900 -- "$PYTHON" \
    scripts/train_detector.py --config "$VIDEO_CFG" --out-dir "$DETECTOR" "${RESUME[@]}" "${DET_EXTRA[@]}"
  log "B1 done"
fi

# ---- Step B2: one evaluation of the selected checkpoint on the test split ----
if [[ -f "$D_RES/test_metrics.json" ]]; then
  log "B2 skipped: $D_RES/test_metrics.json exists"
else
  log "B2 start: test-split evaluation of best.pt"
  run_logged "$LOGS/B2_evaluate_detector.log" flock -w 3600 "$GPU_LOCK" choom -n 900 -- "$PYTHON" \
    scripts/evaluate_detector.py --config "$VIDEO_CFG" --checkpoint "$DETECTOR/best.pt" \
    --out "$D_RES/test_metrics.json" "${EVAL_EXTRA[@]}"
  log "B2 done"
fi

if [[ -n "$RUN_MARKER_DIR" ]]; then
  mkdir -p "$RUN_MARKER_DIR"
  date -u '+%Y-%m-%dT%H:%M:%SZ' > "$RUN_MARKER_DIR/$DONE_MARKER"
  log "created $RUN_MARKER_DIR/$DONE_MARKER"
fi
log "all steps complete"
