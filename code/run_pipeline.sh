#!/bin/bash
# Full analysis pipeline. Run from a directory containing the code files and the three OSF files
#   evaluation_node_representation_data.csv, evaluation_cooperation_data.csv, evaluation_graph_struct_data.csv
# (https://osf.io/8ahkg; SHA-256 checksums are listed in README.md and recorded in results_analysis.json).
# Usage: bash run_pipeline.sh [--quick]     Uses GPUs if available (CPU works, slower).
set -o pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
pick_gpu() {  # least-used GPU by memory, if nvidia-smi exists
  if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | sort -t, -k2 -n | sed -n "$((1 + $1 % 4))p" | cut -d, -f1
  fi
}
NJOBS=${NJOBS:-40} python3 analysis.py $1 > log_analysis.txt 2>&1 &
pa=$!
pids=(); i=0
for V in "prev" "cur" "cur14" "cur_postA" "cur_clock" "cur_noK" "cur_sparse" "cur policy" "cur wd"; do
  CUDA_VISIBLE_DEVICES=$(pick_gpu $i) OMP_NUM_THREADS=2 python3 surrogate.py cv $V $1 > "log_cv_${V// /_}.txt" 2>&1 &
  pids+=($!); i=$((i+1))
done
fail=0
for p in "${pids[@]}"; do wait $p || fail=$((fail+1)); done
CUDA_VISIBLE_DEVICES=$(pick_gpu 0) OMP_NUM_THREADS=4 python3 surrogate.py final $1 > log_final.txt 2>&1 || fail=$((fail+1))
python3 summaries.py $1 > log_summaries.txt 2>&1 || fail=$((fail+1))
wait $pa || fail=$((fail+1))
echo "failures: $fail"
exit $fail
