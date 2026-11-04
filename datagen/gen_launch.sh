#!/bin/bash
# Full synthetic-task generation, resumable, low-priority (good neighbour on the
# shared box — yields to the RSNA CPU job). Run inside tmux session 'datagen'.
set -u
cd ~/arc-prize-2026/datagen
source env.sh
OUT=${OUT:-out}
N=${1:-200}          # tasks per generator (450 gens -> ~450*N tasks)
WORKERS=${2:-6}      # keep well under spare cores
echo "[gen_launch] $(date) n_per_gen=$N workers=$WORKERS out=$OUT"
nice -n 19 $PY gen_tasks.py --out "$OUT" --n-per-gen "$N" --workers "$WORKERS" \
    --instance-difficulty hard
echo "[gen_launch] GEN COMPLETE $(date)"
touch "$OUT/_GEN_DONE"
