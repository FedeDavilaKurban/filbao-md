"""
FilBAO, plan steps 1-2: make the subsamples and measure xi_0(s) and P(k) for each.

    1. Load the MultiDark catalogue (CATALOGUE in src/multidark_data_loader.py), apply the magnitude
       cut, compute the local density rho_k if needed.
    2. Subsamples: split by `split_vars` (one or two variables), plus random dilutions of the
       full sample with the same number of galaxies as a bin (number-density controls).
    3. For the full sample and every subsample: DD(s, mu) -> xi(s, mu) -> monopole xi_0(s),
       saved to data/processed/monopoles/box/.
    4. Auto- and cross-power spectra of all of them in one file, data/processed/pk/box/
       (folded at high k), used by src/bao_fitting.py for the covariance of the fit; the
       error bands of the plots use that same covariance.
       Optional dilution ensemble (n_dilution_ensemble): more random dilutions, monopole only.
    5. Optional diagnostic plots (make_plots), in figures/diagnostics/<run name>/; the 1D xi(s) check
       of the monopoles only with xi_s_check.

Weighted run (exploratory test, weight_run below): instead of a split, Full and Full with every galaxy weighted
by its closeness to the nearest filament, w = [1 - F(d_fil)]^p, one weighted sample per p (e.g. p = 1, 3, 7);
xi_0 and P(k) of the weighted fields (src/multidark_correlation.py, src/multidark_power.py).  Fitted by
desilike_fits.ipynb in its 'weights' mode.

One run per split.  Current plan: two 1D runs, quartiles Q1-Q4 of dist_fil, then quartiles of
log_rho_k (k = knn_k), each with Full and one random dilution of Full to N/4; then a cells run
(split_cells below): chosen cells of the quartiles of dist_fil x the quartiles of log_rho_k, each
cell with the random dilution of Full to its own N.  The run name ends in the split (e.g.
..._dist_fil_Q4), so runs never overwrite each other's files.

Run:  python scripts/multidark_analysis.py   (from any folder)
"""
import os
import re
import sys
import shutil
import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, 'src'))

from multidark_data_loader import (load_catalog, select_sample, split_by_variable, compute_knn_distance,
                                   quantile_edges, galaxy_weights, effective_number, col_latex)
from multidark_correlation import (get_save_filename, compute_xi_s_mu,
                                   compute_monopole_from_xi_s_mu, compute_xi_s)
from multidark_power import measure_spectra
import bao_fitting as bf
from multidark_plotter import (plot_magnitude_hist, plot_bin_data, plot_xi_s_mu,
                               plot_monopoles_combined, plot_xi_s_combined,
                               plot_monopole_to_xi_s_ratio)

# ---------------------------
# CONFIGURATION
# ---------------------------
L = 1000.0                        # box side, h^-1 Mpc
mag_max = float(os.environ.get('FILBAO_MAG', -20.1))   # absolute-magnitude cut (FILBAO_MAG overrides it, e.g. on sersic)

# Correlation function binning
min_sep_2d = 5.0
max_sep_2d = 200.0
bin_size_2d = float(os.environ.get('FILBAO_BINSEP', 2.5))   # bin width (FILBAO_BINSEP overrides it)

# Pair counts are reused if their file exists; set True to recompute them
force_recompute_full = False
force_recompute_bin = True

# Local density: rho_k = k / (4/3 pi r_k^3), r_k = distance to the k-th nearest neighbour, in the
# column log_rho_<k> = log10 rho_k (computed below if a split uses it).  k = 10 as in the Baugh paper
# we want to compare with.  Quantile splits depend only on k (not on the normalisation of rho_k).
knn_k = 100
rho_col = f'log_rho_{knn_k}'

# Split configuration (one or two variables; two -> all combinations)
#   'quantiles' : n_quantiles equal-number bins Q1 (smallest values) ... Qn
#   'cumulative_quantiles' : their sums Q1, Q1+Q2, ..., Q1+...+Q(n-1) (same boundaries; run name ..._cumQ<n>);
#                 set dilution_controls = 'all' for it, so that each sum gets a control of its own N
#   for the density run, replace 'dist_fil' by rho_col
split_vars = [
    {
        'col': 'dist_fil',
        'mode': 'quantiles',
        'n_quantiles': 2
    },
    {
        'col': rho_col,
        'mode': 'quantiles',
        'n_quantiles': 2
    },
]
# Cells of a two-variable quantile split (cells run, 2026-12-14).  None: no cells (a 1D run, or every cell of a 2D
# product).  A list [(i, j), ...]: only these cells are made, in this order, i = quantile of the first variable in
# split_vars and j = quantile of the second, counted from 1 (Q1 = smallest values).  Each variable is cut at the
# quantiles of the whole sample (global edges, the same as in its 1D run at this magnitude cut), so a cell is the
# intersection of two quartiles of the 1D runs.  File names <col1>_Q<i>_<col2>_Q<j> (e.g. dist_fil_Q1_log_rho_10_Q4);
# run name ..._<col1>_Q<n>_<col2>_Q<n>_cells<i><j>-<i><j>-...  Needs two 'quantiles' variables and
# dilution_controls = 'all' (the cells have different N, so each gets the dilution of Full with its own N).
#   (1, 1) filament galaxies at low density      (1, 4) filament galaxies at high density
#   (4, 1) non-filament galaxies at low density  (4, 4) non-filament galaxies at high density
split_cells = [(1, 1), (1, 2), (2, 1), (2, 2)]
# Earlier runs, for reference:
#   quartiles of one variable: split_vars = [{'col': 'dist_fil' (or rho_col), 'mode': 'quantiles', 'n_quantiles': 4}],
#                              split_cells = None, dilution_controls = [0]
#   Fil / NonFil:            {'col': 'dist_fil', 'mode': 'custom_intervals', 'custom_intervals': [(0, 3), (10, 100)]}
#   x dense / underdense:    add {'col': rho_col, 'mode': 'percentile_intervals', 'percentile_intervals': [(0, 84), (84, 100)]}

# Weighted run (exploratory test, 2026-12-14).  None: the split run above.  A dict {'col', 'scheme', 'p'}: the run
# has instead Full and, for each p in the list 'p', Full with each galaxy weighted by w(col) (galaxy_weights in
# src/multidark_data_loader.py; 'rank': w = [1 - F(col)]^p, F = cumulative fraction of col in Full, so w ~ 1 for the
# galaxies closest to a filament and ~ 0 for the farthest; larger p, more weight on the closest).  split_vars,
# split_cells, the dilution controls and the dilution ensemble are then not used.  Sample <bin_desc>
# w<col>_<scheme>p<p> (e.g. wdist_fil_rankp3), run name ..._w<col>_<scheme>p<p1>-<p2>-... (e.g.
# ..._wdist_fil_rankp1-3-7): no file of a split run is overwritten.  desilike_fits.ipynb fits it with
# split_name = 'w<col>_<scheme>p<p1>-<p2>-...'.  (The first weighted run, 2026-12-14, had p = 1 only, named wdist_fil_rank.)
weight_run = None                 # e.g. {'col': 'dist_fil', 'scheme': 'rank', 'p': [1, 3, 7]}

# Random dilutions of the full sample (number-density controls)
# For each bin chosen below, add a random subsample of the FULL sample with exactly the same
# number of galaxies: Full's clustering and BAO with a lower nbar.  Comparing a bin with its
# control separates 'this environment' from 'fewer galaxies'.  Treated as one more bin.
#   'all' : one control per bin      [0, 1] : only for these bins (index in the split)      [] : none
# The seed is part of the file name, so changing it never reuses old pair counts.
# Quantile bins all have N/n_quantiles galaxies (to within one), so one control serves them all: [0].
# Cumulative quantiles have N/n, 2N/n, ...: 'all' (the N/n control is the same file as the quartile run's).
# Cells (split_cells): 'all', one control per cell.
dilution_controls = 'all'
# FILBAO_SPLIT = dfil, rho, cells or halves: one of the runs of the plan instead of the split set above, so that
# several runs can be started one after another on sersic without editing this file.  Unset: the split above.
#   dfil, rho : quartiles of dist_fil, of rho_col        cells, halves : the four extreme cells of the quartiles of
#   dist_fil x rho_col, the four cells of their halves
if os.environ.get('FILBAO_SPLIT'):
    _q = lambda col, n: {'col': col, 'mode': 'quantiles', 'n_quantiles': n}
    split_vars, split_cells, dilution_controls = {
        'dfil': ([_q('dist_fil', 4)], None, [0]),
        'rho': ([_q(rho_col, 4)], None, [0]),
        'cells': ([_q('dist_fil', 4), _q(rho_col, 4)], [(1, 1), (1, 4), (4, 1), (4, 4)], 'all'),
        'halves': ([_q('dist_fil', 2), _q(rho_col, 2)], [(1, 1), (1, 2), (2, 1), (2, 2)], 'all'),
    }[os.environ['FILBAO_SPLIT']]
    weight_run = None
n_dilution_realisations = 1       # > 1: independent controls (seed, seed+1, ...)
dilution_seed = 20261016

# Dilution ensemble (desilike_fits.ipynb, section 5c): n_dilution_ensemble more random dilutions of
# Full, each with the N of a control above, seeds following the controls' (dilution_seed +
# n_dilution_realisations, + 1, ...).  Monopoles only: they are not added to the spectra file or the
# plots (the notebook fits them with the control's covariance: same N, same parent sample).  The
# files depend only on N and the seed, so a later run with the same N reuses them.   0: none.
# For a run that only adds the ensemble, compute_spectra = False and make_plots = False save time.
n_dilution_ensemble = 0

# Cluster runs (scripts/run_dilution_ensemble.sbatch, a SLURM job array): each task computes only the
# ensemble members FILBAO_ENS_FIRST..FILBAO_ENS_LAST (member j has seed dilution_seed +
# n_dilution_realisations + j - 1, as above) and nothing else: no spectra, no monopoles of Full and the
# bins, no plots, so tasks running at the same time never write the same file.  Unset: normal run.
ens_only = os.environ.get('FILBAO_ENS_ONLY') == '1'
if ens_only and weight_run:
    raise ValueError("FILBAO_ENS_ONLY is for the dilution ensemble of a split run: set weight_run = None")
if ens_only:
    n_dilution_ensemble = int(os.environ['FILBAO_N_ENSEMBLE'])
    ens_members = range(int(os.environ['FILBAO_ENS_FIRST']) - 1, int(os.environ['FILBAO_ENS_LAST']))
else:
    ens_members = range(n_dilution_ensemble)

# Power spectra (for the covariance of the BAO fit)
compute_spectra = True             # auto- and cross-spectra of Full + all bins (~1 min per fold level, ~1-2 GB)
pk_ngrid = 384                    # FFT grid per side (k_Nyquist = 1.2 h/Mpc for L = 1000)
pk_n_fold = 2                     # foldings of the box (each doubles the k reach at the same memory)
pk_kuse_frac = 0.6                # each fold level is used up to this fraction of its Nyquist frequency
                                  # (384, 2, 0.6 -> measured to k = 2.9 h/Mpc)

# Diagnostic plots
make_plots = True                 # magnitude histogram, sample maps, xi(s, mu), xi_0 (+ xi(s), ratio: xi_s_check)
xi_s_check = False                # 1D xi(s) of every sample straight from DD(s), plotted with its ratio to xi_0 (a
                                  # check of the monopole, needed by nothing else; a second set of pair counts per
                                  # sample, as slow as the monopole's).  Only with make_plots
plot_errors = True                # error bands on xi_0 and xi(s): the covariance of the BAO fit
                                  # (bao_fitting.gaussian_cov_pk), from the measured spectra

# ---------------------------
# PATHS
# ---------------------------
PROC_DIR = os.path.join(REPO, 'data', 'processed')
paircounts_dir = os.path.join(PROC_DIR, 'pair_counts', 'box')
monopoles_dir = os.path.join(PROC_DIR, 'monopoles', 'box')
xis_dir = os.path.join(PROC_DIR, 'xis', 'box')
spectra_dir = os.path.join(PROC_DIR, 'pk', 'box')

def split_tag(v):
    """Part of the run name for one split variable: its column, plus _Q<n> for a quantile split."""
    tag = re.sub(r'[^\w]', '', v['col'])
    return tag + {'quantiles': f"_Q{v['n_quantiles']}",
                  'cumulative_quantiles': f"_cumQ{v['n_quantiles']}"}.get(v['mode'], '')


def quantile_desc(v, i):
    """<bin_desc> part of quantile i (from 1) of split variable v: <col>_Q<i>, or <col>_Q<i>of<n> for n != 4."""
    n_q = v['n_quantiles']
    col = re.sub(r'[^\w]', '', v['col'])               # (outside the f-string: a backslash there needs Python >= 3.12)
    return f"{col}_Q{i}" + ('' if n_q == 4 else f"of{n_q}")


if split_cells and not weight_run:              # (a weighted run does not use split_vars or split_cells)
    if (len(split_vars) != 2 or any(v['mode'] != 'quantiles' for v in split_vars)):
        raise ValueError("split_cells needs two split_vars in mode 'quantiles'")
    if dilution_controls != 'all':
        raise ValueError("split_cells: set dilution_controls = 'all' (one dilution of Full per cell, at its own N)")
    # e.g. dist_fil_Q4_log_rho_10_Q4_cells11-14-41-44
    split_cols = ("_".join(split_tag(v) for v in split_vars) + "_cells"
                  + "-".join(f"{i}{j}" for i, j in split_cells))
else:
    split_cols = "".join(split_tag(v) for v in split_vars)  # e.g. dist_fil_Q4, log_rho_10_Q4
if weight_run:                                              # e.g. wdist_fil_rank, + p<p> per weighted sample
    weight_ps = list(weight_run.get('p', [1]))
    weight_tag = 'w' + re.sub(r'[^\w]', '', weight_run['col']) + '_' + weight_run['scheme']
    run_name = f"XISMU_box_mag{mag_max:.1f}_{weight_tag}p" + '-'.join(f"{p:g}" for p in weight_ps)
else:
    run_name = f"XISMU_box_mag{mag_max:.1f}_{split_cols}"
plots_dir = os.path.join(REPO, 'figures', 'diagnostics', run_name)


# ---------------------------
# HELPERS
# ---------------------------
def make_bin_desc_from_label(label):
    """
    Bin label -> the <bin_desc> part of the file names.  The fitting notebook uses the same
    string to find each sample's spectrum in the spectra file.
    """
    label = label.replace('d_{fil}', 'dfil')
    label = label.replace('log_{10} rho_3', 'log10rho3')
    for ch in ('$', '\\', '{', '}', '(', ')'):
        label = label.replace(ch, '')
    label = label.replace(',', '_')        # '_' between the two variables ('-' would eat a minus sign)
    label = label.replace(' ', '')
    label = label.replace('<', '-')
    label = label.replace('>', '-')
    label = label.replace('=', '-')
    label = re.sub(r'[^\w\-_\.]', '_', label)     # only letters, numbers, -, _, .
    label = re.sub(r'_+', '_', label)
    label = re.sub(r'-+', '-', label)
    return label


def make_samples(cat):
    """[(label, bin_desc, DataFrame, force_recompute)], the full sample first.  The DataFrame of a weighted
    sample has a column 'weight' (the weight of each galaxy)."""
    if weight_run:
        col, scheme = weight_run['col'], weight_run['scheme']
        out = [('Full Sample', 'full', cat, force_recompute_full)]
        for p in weight_ps:                          # one weighted sample per p
            w = galaxy_weights(cat[col].values, scheme, p)
            lab = (f"Full weighted, $w = [1 - F({col_latex(col)})]^{{{p:g}}}$" if scheme == 'rank'
                   else f"Full weighted by {col} ({scheme}, p = {p:g})")
            print(f"Weights: {scheme} of {col}, p = {p:g}: w in [{w.min():.4g}, {w.max():.4f}], mean {w.mean():.4f};  "
                  f"N = {len(w)}, N_eff = (sum w)^2 / sum w^2 = {effective_number(w):.0f} "
                  f"({effective_number(w) / len(w):.3f} N)")
            out.append((lab, f"{weight_tag}p{p:g}", cat.assign(weight=w), force_recompute_bin))
        return out
    if split_vars:
        bins, labels = split_by_variable(cat, split_vars, cells=split_cells or None)
    else:
        bins, labels = [], []
    n_split = len(bins)                  # bins of the split; the dilutions are appended after them

    # Random dilutions of the full sample, appended as extra bins
    if dilution_controls:
        targets = range(len(bins)) if dilution_controls == 'all' else list(dilution_controls)
        new_bins, new_labels = [], []
        for t in targets:
            n_target = len(bins[t])
            for r in range(n_dilution_realisations):
                seed = dilution_seed + r
                rng = np.random.default_rng(seed)
                idx = np.sort(rng.choice(len(cat), size=n_target, replace=False))
                new_bins.append(cat.iloc[idx])
                new_labels.append(f"Full random N={n_target} r{seed}")
                print(f"Control: random {n_target} of {len(cat)} Full galaxies "
                      f"(matches '{labels[t]}', seed {seed})")
        bins = list(bins) + new_bins
        labels = list(labels) + new_labels

    # <bin_desc>: from the label; for a 1D quantile split, <split tag without _Q<n>>_Q<i> instead
    # (e.g. dist_fil_Q1), so the file names do not depend on the boundary values; for cumulative
    # quantiles <col>_Q1, <col>_Q1-Q2, ... (the first is the same sample, and file, as the quantile Q1).
    # Quartiles keep these names; any other number of quantiles n adds 'of<n>' (dist_fil_Q1of6, ...), so
    # runs with different n never share (or overwrite) a pair-count or monopole file.  Cells: <col1>_Q<i>_<col2>_Q<j>
    # (e.g. dist_fil_Q1_log_rho_10_Q4), also without boundary values
    if split_cells:
        descs = [f"{quantile_desc(split_vars[0], i)}_{quantile_desc(split_vars[1], j)}" for i, j in split_cells]
    elif len(split_vars) == 1 and split_vars[0]['mode'] in ('quantiles', 'cumulative_quantiles'):
        col = re.sub(r'[^\w]', '', split_vars[0]['col'])
        n_q = split_vars[0]['n_quantiles']
        of_n = '' if n_q == 4 else f"of{n_q}"
        if split_vars[0]['mode'] == 'quantiles':
            descs = [f"{col}_Q{i + 1}{of_n}" for i in range(n_split)]
        else:
            descs = [f"{col}_Q1" + (f"-Q{i + 1}" if i else '') + of_n for i in range(n_split)]
    else:
        descs = [make_bin_desc_from_label(lab) for lab in labels[:n_split]]
    descs += [make_bin_desc_from_label(lab) for lab in labels[n_split:]]

    samples = [('Full Sample', 'full', cat, force_recompute_full)]
    samples += [(lab, desc, g, force_recompute_bin) for g, lab, desc in zip(bins, labels, descs)]
    return samples


def weight_p_of(desc):
    """The p of a weighted sample from its <bin_desc> (..._<scheme>p<p>), nan for an unweighted one."""
    m = re.search(r'p([0-9.]+)$', desc) if weight_run and desc != 'full' else None
    return float(m.group(1)) if m else np.nan


def gal_weights(gxs):
    """The weights of a weighted sample (column 'weight'), None for an unweighted one."""
    return gxs['weight'].values if 'weight' in gxs.columns else None


def n_eff_of(gxs):
    """Effective number of galaxies: N_eff = (sum w)^2 / sum w^2 of a weighted sample, N otherwise."""
    w = gal_weights(gxs)
    return len(gxs) if w is None else effective_number(w)


def measure_monopole(gxs, bin_desc, force):
    """xi(s, mu) and its monopole for one sample (weighted if gxs has a column 'weight').  The pair counts
    are reused if saved (unless force); the monopole file is written if missing or if recomputed."""
    params = dict(mag_max=mag_max, min_sep=min_sep_2d, max_sep=max_sep_2d, bin_size=bin_size_2d)
    pc_file = get_save_filename(bin_desc, params, paircounts_dir, filetype='paircounts')
    mono_file = get_save_filename(bin_desc, params, monopoles_dir, filetype='monopole')

    xi, s_bins, mu_bins = compute_xi_s_mu(
        gxs["x"].values, gxs["y"].values, gxs["z"].values,
        min_sep_2d, max_sep_2d, bin_size_2d, boxsize=L,
        paircounts_filename=pc_file, force_recompute=force, weights=gal_weights(gxs))
    s = 0.5 * (s_bins[:-1] + s_bins[1:])
    xi0 = compute_monopole_from_xi_s_mu(xi)

    if force or not os.path.exists(mono_file):
        extra = {} if gal_weights(gxs) is None else dict(n_eff=n_eff_of(gxs), weight_col=weight_run['col'],
                                                         weight_scheme=weight_run['scheme'],
                                                         weight_p=weight_p_of(bin_desc))
        np.savez(mono_file, s=s, xi0=xi0, n_gal=len(gxs), **extra)
        print(f"Saved monopole to {mono_file}")
    return dict(xi_smu=xi, s_bins=s_bins, mu_bins=mu_bins, s=s, xi0=xi0)


# ---------------------------
# DIAGNOSTIC PLOTS
# ---------------------------
def make_diagnostic_plots(cat_full, samples, results, pk_file, pk_labels):
    """All plots of the run, in plots_dir (emptied first)."""
    if os.path.exists(plots_dir):
        shutil.rmtree(plots_dir)
    os.makedirs(plots_dir, exist_ok=True)
    subsample_cols = ([weight_run['col']] if weight_run else
                      [v['col'] for v in split_vars] if split_vars else None)

    # Magnitude cut and the samples (map + histograms of the split variables)
    plot_magnitude_hist(cat_full, mag_max, plots_dir)
    plot_bin_data(samples[0][2], "Full Sample", plots_dir, filename="bin_full_data_randoms.png",
                  subsample_cols=subsample_cols)
    for lab, desc, gxs, _ in samples[1:]:
        plot_bin_data(gxs, lab, plots_dir, filename=f"bin_{desc}_data_randoms.png",
                      subsample_cols=subsample_cols)

    # 1D xi(s), computed directly from DD(s) (checks the monopole: ratio should be 1); only with xi_s_check
    params = dict(mag_max=mag_max, min_sep=min_sep_2d, max_sep=max_sep_2d, bin_size=bin_size_2d)
    xi_s_list = []
    for lab, desc, gxs, force in (samples if xi_s_check else []):
        f = get_save_filename(desc, params, xis_dir, filetype='xi_s')
        try:
            xi_s, s_c = compute_xi_s(gxs["x"].values, gxs["y"].values, gxs["z"].values,
                                     min_sep_2d, max_sep_2d, bin_size_2d, boxsize=L,
                                     paircounts_filename=f, force_recompute=force, weights=gal_weights(gxs))
        except RuntimeError as e:
            # Corrfunc's DD refused the weights on sersic (2026-12-14; its message is printed above this): only this
            # check is lost, not the monopole or the spectra (saved before the plots)
            if gal_weights(gxs) is None:
                raise
            print(f"WARNING: 1D xi(s) of {desc} failed in Corrfunc's DD ({e}): left out of the xi(s) and ratio plots")
            e_s = np.linspace(min_sep_2d, max_sep_2d, int((max_sep_2d - min_sep_2d) / bin_size_2d) + 1)  # as compute_xi_s
            s_c = 0.5 * (e_s[:-1] + e_s[1:])
            xi_s_list.append((s_c, np.full(len(s_c), np.nan)))
            continue
        np.savez(f, s=s_c, xi_s=xi_s)
        xi_s_list.append((s_c, xi_s))

    # xi(s, mu) of every sample, with a common colour scale
    all_xi_flat = np.concatenate([r['xi_smu'].ravel() for r in results])
    vmin_global = np.percentile(all_xi_flat, 1)
    vmax_global = np.percentile(all_xi_flat, 99)
    if vmin_global >= 0:
        vmin_global = -vmax_global / 2
    if vmax_global <= 0:
        vmax_global = -vmin_global / 2
    contour_levels = np.concatenate(([-0.01, -0.005, -0.001], np.logspace(-3, 0, 10)))
    print(f"Global color limits: vmin={vmin_global:.3f}, vmax={vmax_global:.3f}")
    for (lab, desc, _, _), r in zip(samples, results):
        title = r"$\xi(s,\mu)$ Full Sample" if desc == 'full' else rf"$\xi(s,\mu)$ {lab}"
        plot_xi_s_mu(r['xi_smu'], r['s_bins'], r['mu_bins'], title=title,
                     output_folder=plots_dir, plotname=f"xi_s_mu_{desc}.png", min_sep=min_sep_2d,
                     vmin_global=vmin_global, vmax_global=vmax_global,
                     contour_levels=contour_levels, contour_colors='black')

    # Error bands: the same covariance as the BAO fit (bao_fitting.gaussian_cov_pk, with each
    # sample's bias from estimate_bias_independent, as in analyse_sample), joint over all
    # samples so it also contains the cross-covariances between samples; saved for later use
    errors = None
    if plot_errors:
        if os.path.exists(pk_file):
            s_edges = bf.edges_from_centres(results[0]['s'])
            nb_s = len(s_edges) - 1
            lin = bf.linear_theory()
            T = bf.BAOTemplate(*bf.generate_templates(lin=lin), lin)
            spec = bf.load_spectra(pk_file)
            biases = [bf.estimate_bias_independent(r['s'], r['xi0'], s_edges, n_eff_of(g) / L**3, T, L)['b']
                      for (_, _, g, _), r in zip(samples, results)]
            C_xi = bf.gaussian_cov_pk(s_edges, spec, [spec['labels'].index(l) for l in pk_labels],
                                      biases, lin, L)
            cov_file = os.path.join(spectra_dir, f"cov_xi0_{run_name}_binsep{bin_size_2d:.1f}.npz")
            np.savez(cov_file, cov=C_xi, labels=np.array(pk_labels), s_edges=s_edges, biases=biases,
                     note="joint Gaussian covariance of the xi monopoles (bao_fitting.gaussian_cov_pk), "
                          "blocks ordered as labels")
            errors = [np.sqrt(np.diag(C_xi)[i*nb_s:(i+1)*nb_s]) for i in range(len(pk_labels))]
            print(f"Covariance of the fit (gaussian_cov_pk), b = "
                  + ", ".join(f"{b:.2f}" for b in biases) + f" -> {cov_file}")
        else:
            print(f"WARNING: {pk_file} not found (set compute_spectra = True once); no error bands")

    # Combined xi_0, xi(s) and their ratio
    monopoles_list = [(r['s'], r['xi0']) for r in results]
    labels_list = [lab for lab, _, _, _ in samples]
    plot_monopoles_combined(monopoles_list, labels_list, plots_dir,
                            filename='xi0_combined.png', errors=errors)
    if xi_s_check:
        plot_xi_s_combined(xi_s_list, labels_list, plots_dir,
                           filename='xi_s_combined.png', errors=errors)
        plot_monopole_to_xi_s_ratio(monopoles_list, xi_s_list, labels_list, plots_dir)
    print(f"Plots in {plots_dir}")


# ---------------------------
# MAIN
# ---------------------------
def main():
    for d in (paircounts_dir, monopoles_dir, spectra_dir) + ((xis_dir,) if (make_plots and xi_s_check) else ()):
        os.makedirs(d, exist_ok=True)

    # 1. Catalogue
    cat_full = load_catalog()                    # the file set by CATALOGUE in src/multidark_data_loader.py
    cat = select_sample(cat_full, mag_max)
    print(f"Selected {len(cat)} galaxies.")
    # local density log_rho_<k> for any split that uses it (k read from the column name); a weighted run uses
    # only its weight column (split_vars is not used there)
    for col in ({weight_run['col']} if weight_run else {v['col'] for v in split_vars}):
        m = re.fullmatch(r'log_rho_(\d+)', col)
        if m and col not in cat.columns:
            k = int(m.group(1))
            print(f"Computing rho_{k} (distance to the {k}-th nearest neighbour)...")
            nn_dist = compute_knn_distance(cat[['x', 'y', 'z']].values, k=k, boxsize=L)
            cat[col] = np.log10(k / ((4 * np.pi * nn_dist**3) / 3))

    # 2. Subsamples
    samples = make_samples(cat)
    print(f"Split into {len(samples) - 1} bins:")
    for i, (lab, desc, g, _) in enumerate(samples[1:]):
        print(f"  Bin {i}: {len(g)} galaxies, {lab}  [{desc}]")

    # quantile boundaries (1D quantile split), saved with the spectra for the tables and plots
    q_col, q_edges, q_mode = '', np.array([]), ''
    if weight_run:                                   # a weighted run: no quantile edges, split_mode 'weights'
        q_col, q_mode = weight_run['col'], 'weights'
    elif split_cells:                                # cells: both columns, one row of edges per column (global quantiles)
        q_mode = 'cells'
        q_col = np.array([v['col'] for v in split_vars])
        q_edges = np.array([quantile_edges(cat[v['col']].values, v['n_quantiles']) for v in split_vars])
        for c, e in zip(q_col, q_edges):
            print(f"Quantile boundaries of {c} (whole sample): " + ", ".join(f"{x:.4g}" for x in e))
        n_c = split_vars[0]['n_quantiles'] * split_vars[1]['n_quantiles']     # number of cells of the product
        for (i, j), (_, desc, g, _) in zip(split_cells, samples[1:]):
            print(f"  cell ({i}, {j}) {desc}: N = {len(g)} = {n_c * len(g) / len(cat):.3f} x N/{n_c} "
                  f"(1 if the two variables were independent)")
    elif len(split_vars) == 1 and split_vars[0]['mode'] in ('quantiles', 'cumulative_quantiles'):
        q_mode = split_vars[0]['mode']
        q_col = split_vars[0]['col']
        q_edges = quantile_edges(cat[q_col].values, split_vars[0]['n_quantiles'])
        print(f"Quantile boundaries of {q_col}: " + ", ".join(f"{e:.4g}" for e in q_edges))

    # 3. Power spectra of all samples (labels = <bin_desc>, as in the monopole file names), saved
    #    together with the quantile split (split_col, split_edges, split_mode; empty if not a quantile split)
    pk_labels = [desc for _, desc, _, _ in samples]
    pk_file = os.path.join(spectra_dir, f"pk_{run_name}.npz")
    if compute_spectra and not ens_only:
        print(f"\nMeasuring auto/cross power spectra of {pk_labels} ...")
        out = measure_spectra([g[['x', 'y', 'z']].values for _, _, g, _ in samples],
                              pk_labels, L, ng=pk_ngrid, n_fold=pk_n_fold, kuse_frac=pk_kuse_frac, save=None,
                              weights_list=[gal_weights(g) for _, _, g, _ in samples])
        np.savez(pk_file, **out, split_col=q_col, split_edges=q_edges, split_mode=q_mode,
                 split_cells=np.array(split_cells if (split_cells and not weight_run) else [], dtype=int),
                 weight_scheme=weight_run['scheme'] if weight_run else '',
                 weight_p=np.array([weight_p_of(d) for d in pk_labels]))     # p of each label (nan: unweighted)
        print(f"Saved spectra of {pk_labels} -> {pk_file}")

    # 4. Monopoles
    results = []
    for lab, desc, gxs, force in (samples if not ens_only else []):
        print(f"Processing: {lab} -> {desc}")
        results.append(measure_monopole(gxs, desc, force))

    # 4b. Dilution ensemble: more random dilutions of Full, monopoles only (not in the spectra or plots)
    if n_dilution_ensemble > 0 and not weight_run:
        n_targets = sorted({len(g) for lab, _, g, _ in samples if lab.startswith('Full random')})
        for n_target in n_targets:
            for r in ens_members:
                seed = dilution_seed + n_dilution_realisations + r
                idx = np.sort(np.random.default_rng(seed).choice(len(cat), size=n_target, replace=False))
                desc = make_bin_desc_from_label(f"Full random N={n_target} r{seed}")
                print(f"Dilution ensemble {r + 1}/{n_dilution_ensemble}: {n_target} of {len(cat)} Full "
                      f"galaxies, seed {seed} -> {desc}")
                measure_monopole(cat.iloc[idx], desc, force_recompute_bin)

    # 5. Diagnostic plots
    if make_plots and not ens_only:
        make_diagnostic_plots(cat_full, samples, results, pk_file, pk_labels)

    print("Analysis complete.")


if __name__ == "__main__":
    main()
