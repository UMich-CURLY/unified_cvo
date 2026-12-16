#!/usr/bin/env bash
# Frame-to-frame Color CVO on a TUM RGB-D fr1 sequence (paper Table II setting:
# identity for the first frame, previous result as the next initial guess,
# no frame skipping) and RMSE of the relative pose error per second.
#
#   docker run --rm --gpus all -v <data>/rgbd_dataset_freiburg1_desk:/seq \
#       unified_cvo:demo bash /cvo/docker/run_tum.sh /seq [MAX_FRAMES] [PARAMS]
#
# /seq must be writable (assoc.txt and cvo_calib.txt are written there).
# Download: https://cvg.cit.tum.de/rgbd/dataset/freiburg1/rgbd_dataset_freiburg1_desk.tgz
# Paper (Table II, fr1/desk): Color CVO 0.0384 m/s, 2.1422 deg/s.
set -eu
SEQ=$1
MAX_FRAMES=${2:-100000}
ROOT=${CVO_ROOT:-/cvo}
PARAMS=${3:-$ROOT/cvo_params/cvo_rgbd_params.yaml}
OUT=${CVO_OUT_DIR:-$(mktemp -d)}
mkdir -p "$OUT"
python3 -I "$ROOT/docker/tum_tools.py" prepare "$SEQ"
start=$(date +%s)
"$ROOT/build/bin/cvo_align_gpu_rgbd" "$SEQ" "$PARAMS" "$OUT/cvo_traj.txt" 0 "$MAX_FRAMES" > "$OUT/cvo_rgbd.log" 2>&1
end=$(date +%s)
echo "[tum] $(wc -l < "$OUT/cvo_traj.txt") relative poses in $((end - start)) s; trajectory: $OUT/cvo_traj.txt"
echo "[tum] RPE (delta 1 s):"
python3 -I "$ROOT/docker/tum_tools.py" rpe "$SEQ/groundtruth.txt" "$OUT/cvo_traj.txt" 1.0
