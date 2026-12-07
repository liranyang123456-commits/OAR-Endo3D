#!/usr/bin/env bash
set -euo pipefail

if (( $# != 5 )); then
    echo "Usage: bash run_pose_depth_ablation.sh {baseline|official-baseline|virtual} SEQUENCE CALIBRATION RAW_VGGT_RUN OUTPUT" >&2
    exit 2
fi

phase=$1
common=(--sequence "$2" --calibration "$3")
seed=$4
output=$5
python_bin=${PYTHON:-python}
arms=(vggt vggt-pose vggt-depth vggt-ba vggt-official-ba)
raft=()
if [[ -n ${RAFT_CHECKPOINT:-} ]]; then
    raft=(--raft-checkpoint "$RAFT_CHECKPOINT")
fi
mkdir -p "$output"

case "$phase" in
    baseline) arms=("${arms[@]:0:4}") ;;
    official-baseline) arms=(vggt-official-ba) ;;
    virtual) ;;
    *) echo "Unknown experiment phase: $phase" >&2; exit 2 ;;
esac

for arm in "${arms[@]}"; do
    echo "$phase $arm"
    run="$output/$arm"
    if [[ $phase == virtual ]]; then
        [[ -f "$run/metrics_baseline.json" ]]
        "$python_bin" -u prototype.py refine "${common[@]}" --out "$run" \
            --stereo-root .local/vendor/gs2mesh --stereo-checkpoint .local/checkpoints/DLNR_Middlebury.pth \
            > "$output/$arm-refine.log" 2>&1
        "$python_bin" -u prototype.py evaluate "${common[@]}" --out "$run" > "$output/$arm-evaluate.log" 2>&1
    else
        "$python_bin" -u prototype.py fit "${common[@]}" --out "$run" --initializer "$arm" \
            --seed-run "$seed" "${raft[@]}" > "$output/$arm-fit.log" 2>&1
        "$python_bin" -u prototype.py baseline "${common[@]}" --out "$run" > "$output/$arm-baseline.log" 2>&1
    fi
done
