"""
Galaxy catalogue and subsamples for the FilBAO box analysis.

    CATALOGUE             the catalogue file every script and notebook reads (change it here only)
    load_catalog          read it: positions, absolute r magnitude, distance to the nearest filament
    select_sample         absolute-magnitude cut
    compute_knn_distance  distance to the k-th neighbour (for rho_k, the local density)
    quantile_edges        boundaries of n equal-number bins (quartiles for n = 4)
    split_by_variable     subsamples in one variable, or the 2D (cartesian) product of two (or chosen cells of it)
    galaxy_weights        a weight per galaxy from one variable (weighted runs, exploratory)
    effective_number      N_eff = (sum w)^2 / sum w^2 of a weighted sample
"""
import os
import re
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# The galaxy catalogue (MultiDark box, L = 1000 h^-1 Mpc): one file with, per galaxy,
#   x, y, z     position [h^-1 Mpc]
#   mag_r       absolute r magnitude          -> read as mag_abs_r
#   mag_g       absolute g magnitude          (not read)
#   ifil        index of the nearest filament (not read)
#   dfil        distance to that filament [h^-1 Mpc]   -> read as dist_fil
#   long        length of that filament       (not read)
# (2026-12-08; replaces the pair to_mock.csv + mock_withfilament.csv)
CATALOGUE = os.path.join(REPO, 'data', 'raw', 'multidark_fil_2026-12-08.csv')

# column in the file -> name in the pipeline (the names the splits, file names and plots use)
CATALOGUE_COLUMNS = {'x': 'x', 'y': 'y', 'z': 'z', 'mag_r': 'mag_abs_r', 'dfil': 'dist_fil'}
CATALOGUE_HEADER = ['x', 'y', 'z', 'mag_r', 'mag_g', 'ifil', 'dfil', 'long']   # column order, if the file has no header


def load_catalog(path=CATALOGUE):
    """Positions (x, y, z), absolute r magnitude (mag_abs_r) and distance to the nearest filament
    (dist_fil) of every galaxy in the catalogue file."""
    header = pd.read_csv(path, nrows=0).columns.str.strip().tolist()
    if 'x' in header:                                   # file with a header line
        missing = [c for c in CATALOGUE_COLUMNS if c not in header]
        if missing:
            raise ValueError(f"{path}: columns {missing} not found; the file has {header}")
        df = pd.read_csv(path, usecols=lambda c: c.strip() in CATALOGUE_COLUMNS)
        df.columns = df.columns.str.strip()
    else:                                               # no header: columns in the order of CATALOGUE_HEADER
        if len(header) != len(CATALOGUE_HEADER):
            raise ValueError(f"{path}: no header and {len(header)} columns, expected {CATALOGUE_HEADER}")
        df = pd.read_csv(path, header=None, names=CATALOGUE_HEADER, usecols=list(CATALOGUE_COLUMNS))
    df = df.rename(columns=CATALOGUE_COLUMNS)[list(CATALOGUE_COLUMNS.values())]
    print(f"catalogue {os.path.relpath(path, REPO)}: {len(df)} galaxies")
    return df


def select_sample(cat, mag_max, mag_col='mag_abs_r'):
    """Galaxies brighter than mag_max."""
    return cat[cat[mag_col] < mag_max].copy()


def compute_knn_distance(points, k=3, boxsize=None):
    """Distance from each point to its k-th nearest neighbour (periodic if boxsize is given)."""
    if boxsize is not None:
        points = points % boxsize
    tree = cKDTree(points, boxsize=boxsize)
    # the first neighbour is the point itself, so the k-th neighbour is number k + 1; asking for
    # k=[k + 1] returns only that one (not all k + 1 per point: ~10 GB for 8e6 points at k = 80)
    dists, _ = tree.query(points, k=[k + 1], workers=-1)
    return dists[:, 0]


# LaTeX names used in the labels (the labels also become the file names, see
# make_bin_desc_from_label in scripts/multidark_analysis.py)
COL_TO_LATEX = {
    'dist_fil': r'd_{\mathrm{fil}}',
}


def col_latex(col):
    """LaTeX name of a split variable; log_rho_<k> -> log10 rho_k for any k."""
    m = re.fullmatch(r'log_rho_(\d+)', col)
    if m:
        return rf'\log_{{10}}\rho_{{{m.group(1)}}}'
    return COL_TO_LATEX.get(col, col)


def quantile_edges(values, n):
    """Boundaries of n equal-number bins of `values`: the 0, 100/n, ..., 100 percentiles (n + 1 values)."""
    return np.percentile(values, np.linspace(0., 100., n + 1))


def _get_1d_bins(values, col, mode, custom_intervals=None, percentile_intervals=None, n_quantiles=None):
    """Masks and labels for one variable.
      'custom_intervals'     : [(lo, hi), ...] in the variable's units, lo <= x <= hi
      'percentile_intervals' : [(p_lo, p_hi), ...] percentiles of the variable in this catalogue
      'quantiles'            : n_quantiles equal-number bins Q1 (smallest values) ... Qn, half-open
                               e_i <= x < e_{i+1} (the last one closed) so that every galaxy is in
                               exactly one bin; e = quantile_edges(values, n_quantiles)
      'cumulative_quantiles' : the sums Q1, Q1+Q2, ..., Q1+...+Q(n-1) of those bins (e_0 <= x < e_k)
    """
    col_tex = col_latex(col)
    masks, labels = [], []
    if mode == "custom_intervals":
        if custom_intervals is None:
            raise ValueError("custom_intervals must be provided")
        for lo, hi in custom_intervals:
            masks.append((values >= lo) & (values <= hi))
            labels.append(f"${lo:.1f} \\leq {col_tex} \\leq {hi:.1f}$")
    elif mode == "percentile_intervals":
        if percentile_intervals is None:
            raise ValueError("percentile_intervals must be provided")
        for lo_pct, hi_pct in percentile_intervals:
            lo_val = np.percentile(values, lo_pct)
            hi_val = np.percentile(values, hi_pct)
            masks.append((values >= lo_val) & (values <= hi_val))
            labels.append(f"${lo_val:.2f} \\leq {col_tex} \\leq {hi_val:.2f}$")
    elif mode == "quantiles":
        if n_quantiles is None:
            raise ValueError("n_quantiles must be provided")
        e = quantile_edges(values, n_quantiles)
        for i in range(n_quantiles):
            last = i == n_quantiles - 1
            masks.append((values >= e[i]) & ((values <= e[i + 1]) if last else (values < e[i + 1])))
            op = r'\leq' if last else '<'
            labels.append(f"Q{i + 1}: ${e[i]:.2f} \\leq {col_tex} {op} {e[i + 1]:.2f}$")
    elif mode == "cumulative_quantiles":
        # Q1, Q1+Q2, ..., Q1+...+Q(n-1): x < e_k for k = 1 ... n-1, with the same e as 'quantiles', so the
        # first is exactly Q1 (all n quartiles would be the full sample, so that one is not made)
        if n_quantiles is None:
            raise ValueError("n_quantiles must be provided")
        e = quantile_edges(values, n_quantiles)
        for kq in range(1, n_quantiles):
            masks.append((values >= e[0]) & (values < e[kq]))
            name = '+'.join(f'Q{i}' for i in range(1, kq + 1))
            labels.append(f"{name}: ${e[0]:.2f} \\leq {col_tex} < {e[kq]:.2f}$")
    else:
        raise ValueError(f"Unknown binning mode: {mode}")
    return masks, labels


def galaxy_weights(values, scheme='rank', p=1.0):
    """
    Weight of each galaxy from one variable x (e.g. dist_fil), for a weighted run.
      'rank' : w = u^p, with u = 1 - F(x) and F the cumulative fraction of x in this sample: the galaxy with the r-th
               smallest x (r = 1 ... N, ties averaged) has F = (r - 1/2) / N, so u runs uniformly from ~1 (smallest x)
               to ~0 (largest).  p = 0: all weights 1 (Full); p = 1: w = u (mean 1/2, N_eff = 3N/4); larger p puts the
               weight on the smallest x: N_eff / N = (2p + 1) / (p + 1)^2 and the lowest quartile of x holds a fraction
               1 - 0.75^(p + 1) of the total weight (p = 1, 3, 7: N_eff / N = 0.75, 0.44, 0.23; 0.44, 0.68, 0.90).
               A continuous version of a quantile split; the top-hat on the lowest quartile is its p -> infinity side.
    """
    from scipy.stats import rankdata
    values = np.asarray(values, float)
    if scheme == 'rank':
        return (1.0 - (rankdata(values) - 0.5) / len(values))**p
    raise ValueError(f"Unknown weight scheme: {scheme}")


def effective_number(w):
    """N_eff = (sum w)^2 / sum w^2: the number of unweighted galaxies with the same shot noise (N if all w are equal)."""
    w = np.asarray(w, float)
    return w.sum()**2 / np.sum(w**2)


def split_by_variable(cat, var_config, cells=None):
    """
    Subsamples of `cat`.
    var_config: one dict, or a list of one or two dicts, each with
        'col' (column name), 'mode' ('custom_intervals', 'percentile_intervals', 'quantiles' or
        'cumulative_quantiles'),
        and 'custom_intervals', 'percentile_intervals' or 'n_quantiles'.
    Two dicts give the cartesian product (e.g. filament x density); empty cells are skipped.
    Each variable's bins are those of the whole of `cat` (for quantiles: the quantile edges of `cat`).
    cells: two variables only.  [(i, j), ...], bin i of the first variable and bin j of the second, counted
        from 1 (Q1 = 1): only these cells are returned, in this order; an empty one is an error.
        None: every non-empty cell, row by row.
    Returns (bins, labels): list of DataFrames and their plot labels.
    """
    if isinstance(var_config, dict):
        var_config = [var_config]
    if len(var_config) not in (1, 2):
        raise ValueError("split_by_variable supports one or two variables")

    per_var = [_get_1d_bins(cat[c['col']].values, c['col'], c['mode'],
                            c.get('custom_intervals'), c.get('percentile_intervals'), c.get('n_quantiles'))
               for c in var_config]

    if len(var_config) == 1:
        if cells is not None:
            raise ValueError("cells needs two variables")
        masks, labels = per_var[0]
        return [cat.loc[m].copy() for m in masks], list(labels)

    (masks0, labels0), (masks1, labels1) = per_var
    pairs = (list(cells) if cells is not None else
             [(i + 1, j + 1) for i in range(len(masks0)) for j in range(len(masks1))])
    bins, labels = [], []
    for i, j in pairs:
        if not (1 <= i <= len(masks0) and 1 <= j <= len(masks1)):
            raise ValueError(f"cell {(i, j)}: the bins run from 1 to {len(masks0)} and 1 to {len(masks1)}")
        mask = masks0[i - 1] & masks1[j - 1]
        if np.any(mask):
            bins.append(cat.loc[mask].copy())
            labels.append(f"{labels0[i - 1]}, {labels1[j - 1]}")
        elif cells is not None:
            raise ValueError(f"cell {(i, j)} is empty")
    return bins, labels
