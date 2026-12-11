#!/bin/bash
# =====================================================================================================
# FilBAO - octant test (notebooks/exploratory/octant_test.ipynb) on Clemente (IATE), run headless.
#
# One job: a copy of the notebook with the magnitude cut and Corrfunc threads set below,
# notebooks/exploratory/octant_test_mag<MAG>.ipynb, executed in place with nbconvert (outputs kept in it).
# The notebook itself is not changed. Its pair counts, subbox spectra and the fits of the dilution ensemble
# are saved as they are made, so a job that times out or crashes can simply be resubmitted.
#
# Before it runs anything it checks that data/raw holds the same catalogue as the laptop (MD5 sums of
# data/raw/MD5SUMS.txt on the laptop, copied below): the saved pair counts are matched by file name only,
# so counts made from another catalogue would be reused without warning.
#
# Needs: the conda env desilike_cl on clemente: desilike, Corrfunc (built with gcc/14.3.0, see
# run_dilution_ensemble.sbatch: a pip wheel ran on one thread), jupyter/nbconvert and ipykernel, and mpi4py
# built from source against clemente's openmpi module (gcc/14.3.0 + openmpi 4.1.8, no InfiniBand), with
# conda's openmpi/ucx/ucc/libfabric/rdma-core removed: conda's MPI stack (env 'desilike') very likely brought down
# sersic and clemente when desilike started MPI (2026-12-10). So never run this with the env 'desilike'; the
# full-box files of the run (data/processed/pk/box/pk_XISMU_box_mag<MAG>_dist_fil_Q4.npz and the box
# full-box files of the run (data/processed/pk/box/pk_XISMU_box_mag<MAG>_dist_fil_Q4.npz and the box
# monopoles), made by scripts/multidark_analysis.py on clemente.
#
# Use, on clemente, from the codes/ folder:
#   mkdir -p logs
#   sbatch scripts/run_octant_test.sbatch
#   squeue -u $USER ;  tail -f logs/octant_<job>.out
# The cut and threads can be set from the environment (sbatch passes it on):
#   FILBAO_MAG=-20.1 sbatch scripts/run_octant_test.sbatch
# Not on sersic: it has no openmpi module, so desilike_cl's mpi4py has no MPI there (module load stops the run).
# The laptop side (copying inputs here and results back): scripts/octant_test_clemente.sh
# =====================================================================================================
#SBATCH --job-name=filbao-oct
#SBATCH --partition=batch            # 3-day limit, clemente01-06
#SBATCH --time=3-00:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=48           # one node; Corrfunc uses THREADS of them
#SBATCH --output=logs/octant_%j.out
#SBATCH --error=logs/octant_%j.err
# (no --mem: the nodes report 1 MB to SLURM, so any memory request is refused; each has 128 GB)

# ---------------- settings ---------------------------------------------------------------------------
MAG=${FILBAO_MAG:--20.4}              # magnitude cut (sets `mag` in the run copy of the notebook; FILBAO_MAG overrides)
THREADS=${FILBAO_THREADS:-44}         # Corrfunc threads (sets `nthreads`; cores - 4, as multidark_correlation; FILBAO_THREADS overrides)
CONDA_ENV=desilike_cl                 # env on clemente with desilike + Corrfunc + nbconvert, mpi4py on the openmpi module
GCC_MODULE=gcc/14.3.0                 # the compiler Corrfunc was built with (its OpenMP runtime is needed)
MPI_MODULE=openmpi                    # clemente's Open MPI 4.1.8 (under gcc/14.3.0), the one mpi4py in desilike_cl was built against
CODES_DIR=${SLURM_SUBMIT_DIR:-$PWD}   # the codes/ folder (submit, or run with bash, from there)
# -----------------------------------------------------------------------------------------------------

set -eo pipefail                      # no -u: /etc/profile and conda activate use unset variables

source /etc/profile
module load "$GCC_MODULE" "$MPI_MODULE"
source ~/miniconda3/etc/profile.d/conda.sh
conda activate "$CONDA_ENV"

export OMP_NUM_THREADS=$THREADS
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export MPLBACKEND=Agg

cd "$CODES_DIR"
echo "job ${SLURM_JOB_ID:-(no SLURM)} on $(hostname): $SLURM_CPUS_PER_TASK cores, mag $MAG, $THREADS Corrfunc threads, start $(date)"

# 1. the catalogue must be the laptop's (data/raw/MD5SUMS.txt there)
if ! (cd data/raw && md5sum -c - <<'SUMS'
1c39dfc9ed61c3caca9bcb1fbd6c128b  multidark_fil_2026-12-08.csv
SUMS
); then
    echo "STOP: data/raw here is not the laptop's catalogue (multidark_fil_2026-12-08.csv); the saved pair counts would not match"
    exit 1
fi

# 2. the packages the notebook and nbconvert need
python -c "import nbconvert, ipykernel, desilike, Corrfunc" \
    || { echo "STOP: env $CONDA_ENV lacks one of nbconvert, ipykernel, desilike, Corrfunc"; exit 1; }

# 3. the run copy: the notebook with mag and nthreads set in its settings cell
NB_DIR=notebooks/exploratory
NB_RUN=$NB_DIR/octant_test_mag${MAG}.ipynb
python - "$NB_DIR/octant_test.ipynb" "$NB_RUN" "$MAG" "$THREADS" <<'PY'
import json, re, sys
src, dst, mag, threads = sys.argv[1:]
nb = json.load(open(src))
cell = nb['cells'][1]
assert '# ---------------- settings' in ''.join(cell['source']), 'cell 1 is not the settings cell'
def set_value(pattern, name, value):
    # replace the value of one settings line, keeping its comment
    hits = [i for i, l in enumerate(cell['source']) if re.match(pattern, l)]
    assert len(hits) == 1, f'{name}: {len(hits)} matching lines'
    line = cell['source'][hits[0]]
    comment = line[line.index('#'):] if '#' in line else '\n'
    cell['source'][hits[0]] = f'{name} = {value}'.ljust(36) + comment
set_value(r'^mag = \S+\s', 'mag', mag)
set_value(r'^nthreads = (None|\d+)\s', 'nthreads', threads)
json.dump(nb, open(dst, 'w'), indent=1, ensure_ascii=False)
print(f'{dst}: mag = {mag}, nthreads = {threads}')
PY

# 4. run it (cwd = the notebook's folder, as in Jupyter); kernel: the python of this env
jupyter nbconvert --to notebook --execute --inplace \
    --ExecutePreprocessor.timeout=-1 --ExecutePreprocessor.kernel_name=python3 "$NB_RUN"
echo "done $(date): $NB_RUN"
