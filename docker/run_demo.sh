#!/usr/bin/env bash
# Headless Unified CVO demo (needs an NVIDIA GPU: docker run --gpus all ...).
#  1. README example: color CVO on demo_data/source.pcd + target.pcd
#     (cvo_outdoor_params.yaml); report the mean nearest-neighbour distance
#     between the two clouds before and after registration.
#  2. Ground-truth check: target = T_gt * source (about 10 deg, 0.26 m);
#     geometric-only CVO and color CVO must recover inv(T_gt).
# Prints "[demo] RESULT: PASS" or "[demo] RESULT: FAIL".
set -u
ROOT=${CVO_ROOT:-/cvo}
BIN=$ROOT/build/bin
TOOLS="python3 -I $ROOT/docker/cvo_demo_tools.py"
OUT=${CVO_OUT_DIR:-$(mktemp -d)}
PARAMS=$ROOT/cvo_params/cvo_outdoor_params.yaml
ROT_TOL_DEG=${ROT_TOL_DEG:-1.0}
TRANS_TOL_M=${TRANS_TOL_M:-0.02}
mkdir -p "$OUT"
cd "$OUT" || exit 1
status=0

n_points() { awk '/^POINTS/ {print $2; exit}' "$1"; }

echo "[demo] output directory: $OUT"
if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
else
    echo "[demo] WARNING: nvidia-smi not found; CVO needs a CUDA GPU (--gpus all)"
fi

echo "[demo] === 1. README example: color registration of demo_data/source.pcd and target.pcd ==="
mkdir -p readme && cd readme || exit 1
if "$BIN/cvo_align_gpu_two_color_pcd" "$ROOT/demo_data/source.pcd" "$ROOT/demo_data/target.pcd" "$PARAMS" > align.log 2>&1; then
    grep -E "Start align|Average registration time" align.log
    echo "[demo] estimated transform (target -> source frame):"
    $TOOLS transform align.log
    n_tgt=$(n_points "$ROOT/demo_data/target.pcd")
    before=$($TOOLS residual "$n_tgt" before_align.pcd)
    after=$($TOOLS residual "$n_tgt" after_align.pcd)
    echo "[demo] mean NN distance target->source: before ${before} m, after ${after} m"
    if python3 -c "import sys; sys.exit(0 if float('$after') < float('$before') else 1)"; then
        echo "[demo] readme example: OK (clouds closer after registration)"
    else
        echo "[demo] readme example: FAIL"; status=1
    fi
else
    tail -20 align.log; echo "[demo] readme example: binary failed"; status=1
fi
cd "$OUT" || exit 1

echo "[demo] === 2. ground-truth check: target = T_gt * source ==="
mkdir -p gt && cd gt || exit 1
$TOOLS make-gt "$ROOT/demo_data/source.pcd" target_gt.pcd
for mode in geometric color; do
    if [ "$mode" = geometric ]; then exe=cvo_align_gpu_two_pcd; else exe=cvo_align_gpu_two_color_pcd; fi
    mkdir -p "$mode"
    if (cd "$mode" && "$BIN/$exe" "$ROOT/demo_data/source.pcd" ../target_gt.pcd "$PARAMS" > align.log 2>&1); then
        read -r rot trans < <($TOOLS gt-error "$mode/align.log")
        time_s=$(awk '/Average registration time/ {print $NF}' "$mode/align.log")
        echo "[demo] $mode CVO: rotation error ${rot} deg, translation error ${trans} m, time ${time_s} s"
        if python3 -c "import sys; sys.exit(0 if float('$rot') < $ROT_TOL_DEG and float('$trans') < $TRANS_TOL_M else 1)"; then
            echo "[demo] $mode: OK"
        else
            echo "[demo] $mode: FAIL (tolerance ${ROT_TOL_DEG} deg / ${TRANS_TOL_M} m)"; status=1
        fi
    else
        tail -20 "$mode/align.log"; echo "[demo] $mode: binary failed"; status=1
    fi
done

if [ "$status" -eq 0 ]; then echo "[demo] RESULT: PASS"; else echo "[demo] RESULT: FAIL"; fi
exit "$status"
