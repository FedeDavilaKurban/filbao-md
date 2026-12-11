#!/bin/bash
# =====================================================================================================
# FilBAO - octant test on Clemente, laptop side: copy what the run needs to clemente (push) and its
# results back (pull). Run on the laptop from the codes/ folder:
#   bash scripts/octant_test_clemente.sh push      # then, on clemente: sbatch scripts/run_octant_test.sbatch
#   bash scripts/octant_test_clemente.sh pull      # when the job is done
# push copies: the notebook, the job script, and the pair counts and subbox spectra of MAG already made
# here (so they are not recounted there). It does not copy src/: it only lists the files of src/ that
# differ from clemente's, for you to decide.
# pull copies back: the executed notebook (octant_test_mag<MAG>.ipynb), the pair counts and subbox spectra
# of MAG, the fits of the dilution ensemble, and the figures of MAG.
# =====================================================================================================
set -euo pipefail

# ---------------- settings ---------------------------------------------------------------------------
CLEMENTE="fdavilakurban@clemente"                  # how you ssh to clemente, e.g. user@host or the alias in ~/.ssh/config: FILL IN
REMOTE="/home/fdavilakurban/Proyectos/filbao/multidark/codes"                    # the codes/ folder on clemente (absolute path): FILL IN
MAG=${FILBAO_MAG:--20.4}     # magnitude cut of the run (as MAG in run_octant_test.sbatch; FILBAO_MAG overrides)
# -----------------------------------------------------------------------------------------------------

[[ -n "$CLEMENTE" && -n "$REMOTE" ]] || { echo "set CLEMENTE and REMOTE at the top of $0"; exit 1; }
[[ -d notebooks/exploratory && -d data/processed ]] || { echo "run this from the codes/ folder"; exit 1; }

PC=data/processed/pair_counts/subboxes
PK=data/processed/pk/subboxes
FITS=data/processed/fits/dilution_ensemble_subboxes
FIG=figures/octant_test

case "${1:-}" in
push)
    ssh "$CLEMENTE" "mkdir -p '$REMOTE/$PC' '$REMOTE/$PK' '$REMOTE/logs' '$REMOTE/scripts' '$REMOTE/notebooks/exploratory'"
    rsync -av notebooks/exploratory/octant_test.ipynb "$CLEMENTE:$REMOTE/notebooks/exploratory/"
    rsync -av scripts/run_octant_test.sbatch "$CLEMENTE:$REMOTE/scripts/"
    rsync -av --include="mag=${MAG}_*" --exclude='*' "$PC/" "$CLEMENTE:$REMOTE/$PC/"
    rsync -av --include="pk_XISMU_box_mag${MAG}_*" --exclude='*' "$PK/" "$CLEMENTE:$REMOTE/$PK/"
    echo; echo "src/ files that differ from clemente's (nothing copied; empty list: same code):"
    rsync -rcn --out-format='  %n' src/ "$CLEMENTE:$REMOTE/src/" | grep -v '/$' || true
    echo; echo "now, on clemente:  cd $REMOTE && sbatch scripts/run_octant_test.sbatch"
    ;;
pull)
    rsync -av "$CLEMENTE:$REMOTE/notebooks/exploratory/octant_test_mag${MAG}.ipynb" notebooks/exploratory/
    rsync -av --include="mag=${MAG}_*" --exclude='*' "$CLEMENTE:$REMOTE/$PC/" "$PC/"
    rsync -av --include="pk_XISMU_box_mag${MAG}_*" --exclude='*' "$CLEMENTE:$REMOTE/$PK/" "$PK/"
    mkdir -p "$FITS" "$FIG"
    rsync -av "$CLEMENTE:$REMOTE/$FITS/" "$FITS/"
    rsync -av --include="*_mag${MAG}_*/***" --exclude='*' "$CLEMENTE:$REMOTE/$FIG/" "$FIG/"
    ;;
*)
    echo "usage: bash $0 push|pull"; exit 1
    ;;
esac
