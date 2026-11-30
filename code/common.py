"""Shared conventions, helpers and statistics for the CON2PHYS questions.

Every question notebook imports this module so that the same definitions are
used everywhere:

* Recording = 0 s ... ``recording_end(m)`` (LFP length; equals the last spike).
* Trials    = ``clean_trials`` (no NaNs, events in order).
* Units     = rate >= ``MIN_RATE_HZ`` in the analysis window and non-zero
              variance (all analyses except Q1, which keeps every unit).
* Stats     = one value per mouse and group -> mean, bootstrap 95% CI over
              mice, Friedman test, paired Wilcoxon tests with Holm correction.
* Decision  = top group is chosen only if Friedman p < ALPHA and it beats every
              other group in the Holm-corrected paired tests.
"""
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

# ----------------------------------------------------------------------------
# Paths and constants
# ----------------------------------------------------------------------------
CODE_DIR = Path(__file__).resolve().parent
DATA_DIR = CODE_DIR.parent / "data"
OUTPUT_DIR = CODE_DIR.parent / "output"

MICE = range(1, 19)
AREAS = [1, 2, 3]
AREA_PAIRS = [(1, 2), (1, 3), (2, 3)]
PAIR_LABELS = [f"{a}-{b}" for a, b in AREA_PAIRS]

FS_LFP = 500          # Hz, LFP sampling rate
MIN_RATE_HZ = 1.0     # unit inclusion threshold (Q4, Q5, Q10)
N_BOOT = 10_000       # bootstrap resamples over mice
SEED = 0
ALPHA = 0.05


def fig_dir(question):
    """Figure folder for a question, e.g. fig_dir(5) -> output/figures_q5."""
    d = OUTPUT_DIR / f"figures_q{question}"
    d.mkdir(parents=True, exist_ok=True)
    return d


# ----------------------------------------------------------------------------
# Loading
# ----------------------------------------------------------------------------
def recording_end(mouse_id):
    """End of the recording in s (LFP length; matches the last spike)."""
    lfp = np.load(DATA_DIR / str(mouse_id) / "lfp_1.npy", mmap_mode="r")
    return lfp.shape[1] / FS_LFP


def clean_trials(trials):
    """Drop trials with missing values or event times out of order."""
    t = trials.dropna().copy()
    ok = ((t["trial_start"] <= t["stim_start"])
          & (t["stim_start"] <= t["outcome"])
          & (t["outcome"] <= t["trial_end"]))
    return t[ok]


def load_mouse(mouse_id, clean=True):
    """Return dict with spikes/clusters (sorted by time), unit ids/areas, trials, t_end."""
    d = DATA_DIR / str(mouse_id)
    spikes = np.load(d / "spikes.npy").squeeze()
    clusters = np.load(d / "clusters.npy").squeeze()
    order = np.argsort(spikes, kind="stable")
    ba = np.load(d / "brain_area.npy", allow_pickle=True).item()
    trials = pd.read_csv(d / "trial_data.csv", index_col=0)
    return {
        "mouse_id": mouse_id,
        "spikes": spikes[order],
        "clusters": clusters[order],
        "unit_ids": np.asarray(ba["cluster_id"]),
        "unit_areas": np.asarray(ba["brain_area"]).astype(int),
        "trials": clean_trials(trials) if clean else trials,
        "t_end": recording_end(mouse_id),
    }


def load_lfp(mouse_id, area):
    """LFP of one area, channels x samples (V)."""
    return np.load(DATA_DIR / str(mouse_id) / f"lfp_{area}.npy")


# ----------------------------------------------------------------------------
# Spikes
# ----------------------------------------------------------------------------
def unit_rates(spikes, clusters, unit_ids, t_end, t0=0.0):
    """Mean firing rate (Hz) of each unit between t0 and t_end."""
    m = (spikes >= t0) & (spikes < t_end)
    ids, counts = np.unique(clusters[m], return_counts=True)
    lookup = dict(zip(ids, counts))
    return np.array([lookup.get(u, 0) for u in unit_ids]) / (t_end - t0)


def bin_spikes(spikes, clusters, unit_ids, bin_size, t_end, t0=0.0):
    """Spike-count matrix (units x bins) on a regular grid from t0 to t_end."""
    n_bins = int(np.ceil((t_end - t0) / bin_size))
    edges = t0 + np.arange(n_bins + 1) * bin_size
    X = np.zeros((len(unit_ids), n_bins), dtype=np.float32)
    for i, u in enumerate(unit_ids):
        X[i], _ = np.histogram(spikes[clusters == u], bins=edges)
    return X


def spikes_by_unit(spikes, clusters, unit_ids):
    """dict unit_id -> sorted spike times."""
    order = np.argsort(clusters, kind="stable")
    cl, sp = clusters[order], spikes[order]
    uids, starts = np.unique(cl, return_index=True)
    ends = np.r_[starts[1:], len(cl)]
    per_unit = {u: np.sort(sp[s:e]) for u, s, e in zip(uids, starts, ends)}
    return {u: per_unit.get(u, np.array([])) for u in unit_ids}


def event_aligned_counts(unit_spikes, event_times, rel_edges):
    """Spike counts (n_events x n_bins) in bins defined relative to each event."""
    edges = np.asarray(event_times)[:, None] + np.asarray(rel_edges)[None, :]
    idx = np.searchsorted(unit_spikes, edges)
    return np.diff(idx, axis=1)


def include_units(X, bin_size, min_rate=MIN_RATE_HZ):
    """Mask of units with mean rate >= min_rate and non-zero variance.

    X: units x samples count matrix (samples can be bins or trials*bins)."""
    X = np.asarray(X).reshape(len(X), -1)
    rate = X.mean(axis=1) / bin_size
    return (rate >= min_rate) & (X.var(axis=1) > 0)


# ----------------------------------------------------------------------------
# Correlations
# ----------------------------------------------------------------------------
def corr_matrix(X):
    """Pearson correlation matrix between rows of X (NaN for zero-variance rows)."""
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.corrcoef(np.asarray(X, dtype=np.float64))


def _summ(v):
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return {"signed": np.nan, "abs": np.nan, "positive": np.nan, "n_pairs": 0}
    return {"signed": v.mean(), "abs": np.abs(v).mean(),
            "positive": np.maximum(v, 0).mean(), "n_pairs": len(v)}


def within_area_r(C, areas):
    """Per area: mean signed r (main), mean |r|, mean positive r over unit pairs."""
    areas = np.asarray(areas)
    out = {}
    for a in AREAS:
        idx = np.where(areas == a)[0]
        sub = C[np.ix_(idx, idx)]
        out[a] = _summ(sub[np.triu_indices(len(idx), k=1)])
    return out


def cross_area_r(C, areas):
    """Per area pair: mean signed r (main), mean |r|, mean positive r over cross-area pairs."""
    areas = np.asarray(areas)
    return {f"{a}-{b}": _summ(C[np.ix_(areas == a, areas == b)].ravel())
            for a, b in AREA_PAIRS}


# ----------------------------------------------------------------------------
# Statistics (identical for every question)
# ----------------------------------------------------------------------------
def bootstrap_ci(v, n_boot=N_BOOT, seed=SEED):
    """95% percentile bootstrap CI of the mean (resampling mice)."""
    v = np.asarray(v, dtype=float)
    v = v[np.isfinite(v)]
    rng = np.random.default_rng(seed)
    boots = rng.choice(v, size=(n_boot, len(v)), replace=True).mean(axis=1)
    return tuple(np.percentile(boots, [2.5, 97.5]))


def summarize(wide, higher_is_better=True, name=""):
    """Group summary + Friedman + Holm-corrected paired Wilcoxon tests.

    wide: DataFrame, rows = mice, columns = groups (areas, pairs, segments).
    Only mice with a value in every column enter the paired tests.
    Returns dict with 'table', 'friedman_p', 'pairs', 'n_complete', 'higher_is_better'.
    """
    rows = []
    for g in wide.columns:
        v = wide[g].dropna().values
        lo, hi = bootstrap_ci(v)
        rows.append({"group": g, "mean": v.mean(), "ci_low": lo, "ci_high": hi,
                     "median": np.median(v), "n_mice": len(v)})
    table = pd.DataFrame(rows).set_index("group")

    complete = wide.dropna()
    fried_p = stats.friedmanchisquare(*[complete[g] for g in wide.columns]).pvalue

    prs, raw = [], []
    for a, b in combinations(wide.columns, 2):
        res = stats.wilcoxon(complete[a], complete[b])
        raw.append(res.pvalue)
        prs.append({"a": a, "b": b, "delta_mean": (complete[a] - complete[b]).mean(),
                    "W": res.statistic, "p": res.pvalue,
                    "a_gt_b": f"{int((complete[a] > complete[b]).sum())}/{len(complete)}"})
    p_holm = multipletests(raw, method="holm")[1]
    pairs = pd.DataFrame(prs)
    pairs["p_holm"] = p_holm

    res = {"name": name, "table": table, "friedman_p": fried_p, "pairs": pairs,
           "n_complete": len(complete), "higher_is_better": higher_is_better}
    res["decision"] = decide(res)
    return res


def decide(res, alpha=ALPHA):
    """Top group if Friedman p < alpha and it beats every other group (Holm p < alpha)."""
    t = res["table"]["mean"]
    best = t.idxmax() if res["higher_is_better"] else t.idxmin()
    if not res["friedman_p"] < alpha:
        return "no differences"
    for _, r in res["pairs"].iterrows():
        if best in (r["a"], r["b"]):
            other = r["b"] if r["a"] == best else r["a"]
            d = r["delta_mean"] if r["a"] == best else -r["delta_mean"]
            better = d > 0 if res["higher_is_better"] else d < 0
            if not (better and r["p_holm"] < alpha):
                return "no differences"
    return best


def report(res, decimals=2, units=""):
    """Print the questionnaire-ready table, the tests and the decision."""
    f = f"{{:.{decimals}f}}"
    if res["name"]:
        print(f"=== {res['name']} ===")
    for g, r in res["table"].iterrows():
        print(f"  {g}: mean = {f.format(r['mean'])}, 95% CI = "
              f"[{f.format(r['ci_low'])}, {f.format(r['ci_high'])}] {units} "
              f"(median {f.format(r["median"])}, n = {int(r["n_mice"])})")
    print(f"  Friedman p = {res['friedman_p']:.3g} (n = {res['n_complete']} mice)")
    for _, r in res["pairs"].iterrows():
        print(f"  {r['a']} vs {r['b']}: dmean = {r['delta_mean']:+.4g}, "
              f"Wilcoxon p = {r['p']:.3g}, p_Holm = {r['p_holm']:.3g}; "
              f"{r['a']} > {r['b']} in {r['a_gt_b']} mice")
    print(f"  Decision: {res['decision']}")


def to_rows(res, question, units, decimals=2):
    """Long-format rows for output/answers_table.csv."""
    out = []
    for g, r in res["table"].iterrows():
        out.append({"question": question, "analysis": res["name"], "group": g,
                    "mean": round(r["mean"], decimals),
                    "ci": f"[{r['ci_low']:.{decimals}f}, {r['ci_high']:.{decimals}f}]",
                    "median": round(r["median"], decimals), "units": units,
                    "n_mice": int(r["n_mice"]), "friedman_p": res["friedman_p"],
                    "pairwise_p_holm": "; ".join(f"{p.a} vs {p.b}: {p.p_holm:.3g}"
                                                 for p in res["pairs"].itertuples()),
                    "decision": res["decision"]})
    return out


def save_answer(res, question, units, decimals=2):
    """Write/replace this question's rows in output/answers_table.csv."""
    path = OUTPUT_DIR / "answers_table.csv"
    new = pd.DataFrame(to_rows(res, question, units, decimals))
    if path.exists():
        old = pd.read_csv(path)
        old = old[~((old["question"] == question) & (old["analysis"] == res["name"]))]
        new = pd.concat([old, new], ignore_index=True)
    new.sort_values(["question", "analysis", "group"], key=lambda s: s.astype(str)) \
       .to_csv(path, index=False)
    return path


# ----------------------------------------------------------------------------
# Outliers (used in Q3 only)
# ----------------------------------------------------------------------------
def drop_outlier_mice(wide, k=3.0):
    """Set to NaN any value > mean + k*SD of the *other* mice in the same column.

    Returns (cleaned wide, list of (mouse, group, value) removed)."""
    w = wide.copy()
    removed = []
    for g in w.columns:
        for m in w.index:
            others = wide.loc[wide.index != m, g].dropna()
            v = wide.loc[m, g]
            if np.isfinite(v) and v > others.mean() + k * others.std(ddof=1):
                removed.append((m, g, v))
                w.loc[m, g] = np.nan
    return w, removed
