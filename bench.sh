#!/usr/bin/env bash
# usage: bash bench.sh <graph> <L> <reps> <threads...>
#   e.g. bash bench.sh k49_norm_10NN 7 5 1 2
# Appends one line per run to results/timings.csv (sequential once, then omp/pthreads/cilk for every thread count).
set -u
mkdir -p results
F=results/timings.csv
[ -f "$F" ] || echo "graph,backend,threads,L,rep,t_P,t_attr,t_build,t_com,t_walk" > "$F"
G=$1; L=$2; R=$3; shift 3
./tsne_seq data/$G $L $R | grep '^CSV,' | sed 's/^CSV,//' >> "$F"
for T in "$@"; do
  OMP_NUM_THREADS=$T ./tsne_omp  data/$G $L $R | grep '^CSV,' | sed 's/^CSV,//' >> "$F"
  NT=$T              ./tsne_pth  data/$G $L $R | grep '^CSV,' | sed 's/^CSV,//' >> "$F"
  CILK_NWORKERS=$T   ./tsne_cilk data/$G $L $R | grep '^CSV,' | sed 's/^CSV,//' >> "$F"
done
echo "done: $F"
