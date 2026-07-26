#!/usr/bin/env bash
# Batch design optimization: repeatedly picks a random contact-trajectory file
# from DATA_DIR and runs the gradient-descent kinematic-tree optimization on it.
# Adjust --tree_struct / --mimic_arr / --steps below for your target hand.
set -euo pipefail

DATA_DIR="../data/oakink_contact_tip"
NUM_RUNS=5000

# Collect all candidate files (adjust the pattern if needed, e.g. *.npz)
mapfile -t FILES < <(find "$DATA_DIR" -maxdepth 1 -type f -name '*.npz')

if [[ ${#FILES[@]} -eq 0 ]]; then
    echo "No files found in $DATA_DIR"
    exit 1
fi

for (( i=1; i<=NUM_RUNS; i++ )); do
    # Pick a random file from the list
    rand_index=$(( RANDOM % ${#FILES[@]} ))
    file="${FILES[$rand_index]}"

    # Strip directory and extension to get seq_name
    base="$(basename "$file")"
    seq_name="${base%.*}"

    echo "Run $i/$NUM_RUNS with seq_name=$seq_name"

    python ktree_rotbnt_offsetfix.py \
        --seq_name "$seq_name" \
        --steps 1000 \
        --save \
        --tree_struct 1-3-4 \
        --mimic_arr 0110111 \
        --out_dir ktree_light \
        --seed -1 || echo "Run $i failed (exit $?) – continuing"
done
