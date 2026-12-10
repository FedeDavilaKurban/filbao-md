#!/bin/bash
# =====================================================================================================
# FilBAO - dilution ensemble on Clemente (IATE): random dilutions of Full, monopoles only.
#
# A SLURM job array. The members j = FIRST_MEMBER..LAST_MEMBER are cut into chunks of CHUNK members; each
# array task runs PER_JOB chunks side by side (one python process per chunk, THREADS Corrfunc threads each),
# because this account may run only 2 jobs at a time (MaxJobs = 2): each job then uses most of a node.
# Each process computes its members for every dilution size of the run in scripts/multidark_analysis.py
# (one size, N/4, in the quartile run). Member j has seed dilution_seed + n_dilution_realisations + j - 1
# (20261016 + j now) and writes ..._FullrandomN-<N>r<seed>.npz, exactly as n_dilution_ensemble does on
# the laptop, so the laptop can compute members 1..FIRST_MEMBER-1 and clemente the rest, with no overlap.
# With force_recompute_bin = True in multidark_analysis.py, a resubmitted task recomputes its members:
#   sbatch --array=<ids> scripts/run_dilution_ensemble.sbatch
#
# Current run (2026-12-09, mag -20.4, catalogue multidark_fil_2026-12-08.csv): the laptop does members
# 1..50 (n_dilution_ensemble = 50), clemente 51..500 -> ensemble of 500 (plus the original dilution r20261016).
#
# Needs: the FILBAO_ENS_* hook in scripts/multidark_analysis.py (ensemble-only mode), and Corrfunc in the
# conda env compiled on clemente with gcc/14.3.0 (OpenMP + AVX2; a pip wheel built with the old compiler
# ran on one thread, ~15x slower).
#
# Use, on clemente, from the codes/ folder (the one with scripts/, src/, data/):
#   mkdir -p logs
#   sbatch scripts/run_dilution_ensemble.sbatch
#   squeue -u $USER ;  tail logs/dil_<job>_<task>_p<k>.out
# =====================================================================================================
#SBATCH --job-name=filbao-dil
#SBATCH --partition=batch            # 3-day limit, clemente01-06
#SBATCH --time=12:00:00              # per task (PER_JOB chunks in parallel, CHUNK members each)
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=48           # PER_JOB x THREADS
#SBATCH --array=0-5%2                # ceil((LAST_MEMBER - FIRST_MEMBER + 1) / (CHUNK * PER_JOB)) = ceil(450/75) = 6 tasks; %2 = account limit
#SBATCH --output=logs/dil_%A_%a.out
#SBATCH --error=logs/dil_%A_%a.err
# (no --mem: the nodes report 1 MB to SLURM, so any memory request is refused; each has 128 GB)

# ---------------- settings ---------------------------------------------------------------------------
FIRST_MEMBER=51                       # first member computed here (the laptop did 1..FIRST_MEMBER-1)
LAST_MEMBER=500                       # last member
CHUNK=25                              # members per python process
PER_JOB=3                             # processes per array task; --array must cover 0..ceil((LAST-FIRST+1)/(CHUNK*PER_JOB))-1
THREADS=16                            # Corrfunc threads per process (multidark_correlation uses min(cores - 4, 16))
CONDA_ENV=filbao2                     # env on clemente with numpy, pandas, scipy, Corrfunc (built with gcc 14.3.0)
GCC_MODULE=gcc/14.3.0                 # the compiler Corrfunc was built with (its OpenMP runtime is needed)
CATALOGUE_MD5="1c39dfc9ed61c3caca9bcb1fbd6c128b  multidark_fil_2026-12-08.csv"   # md5sum on the laptop
CODES_DIR=$SLURM_SUBMIT_DIR           # the codes/ folder (submit from there)
# -----------------------------------------------------------------------------------------------------

set -eo pipefail                      # no -u: /etc/profile and conda activate use unset variables

# environment
source /etc/profile
module load "$GCC_MODULE"
source ~/miniconda3/etc/profile.d/conda.sh
conda activate "$CONDA_ENV"

export OMP_NUM_THREADS=$THREADS
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export FILBAO_ENS_ONLY=1
export FILBAO_N_ENSEMBLE=$LAST_MEMBER     # only used in the progress messages

cd "$CODES_DIR"
echo "job $SLURM_ARRAY_JOB_ID task $SLURM_ARRAY_TASK_ID on $(hostname): $SLURM_CPUS_PER_TASK cores, start $(date)"

# the catalogue must be the laptop's: another one gives another N (and other dilutions) without any error
if ! (cd data/raw && echo "$CATALOGUE_MD5" | md5sum -c -); then
    echo "STOP: data/raw on clemente is not the laptop's catalogue"
    exit 1
fi

# one python process per chunk, in the background; each writes its own log
pids=()
for (( k = 0; k < PER_JOB; k++ )); do
    c=$(( SLURM_ARRAY_TASK_ID * PER_JOB + k ))              # chunk number
    first=$(( FIRST_MEMBER + c * CHUNK ))
    last=$(( first + CHUNK - 1 ))
    (( last > LAST_MEMBER )) && last=$LAST_MEMBER
    (( first > LAST_MEMBER )) && continue
    log=logs/dil_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}_p${k}
    echo "  process $k: members $first..$last -> $log.out"
    FILBAO_ENS_FIRST=$first FILBAO_ENS_LAST=$last python -u scripts/multidark_analysis.py > "$log.out" 2> "$log.err" &
    pids+=($!)
done

# wait for all of them; the task fails if any process failed
status=0
for p in "${pids[@]}"; do
    wait "$p" || status=1
done
echo "done $(date), status $status"
exit $status
