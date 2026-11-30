# CON2PHYS submission – analysis code

Code and filled questionnaire for the CON2PHYS analysis questions (18 mice, three brain areas: spikes, LFP, trial data).
Questions 1–5 and 10–14 were answered; questions 6–9 and 15 were not analysed.

## Contents

| Path | Description |
|---|---|
| `questionnaire_quiroli_submission_compressed.pdf` | Filled questionnaire (answers, estimates, methods text, ratings) |
| `code/common.py` | Shared loaders, trial cleaning, unit inclusion and statistics used by every notebook |
| `code/questionN.ipynb` | One notebook per question (methods description at the top, results and answer at the end) |
| `requirements.txt` | Python packages (tested with Python 3.13) |

The data and the generated outputs (figures, cached results, `answers_table.csv`) are not included.

## Shared conventions (`code/common.py`)

- **Recording:** 0 s to the end of the LFP recording.
- **Trials:** trials with missing values or out-of-order events are removed (`clean_trials`).
- **Units:** mean rate ≥ 1 Hz and non-zero variance (Q4, Q5, Q10); ≥ 0.5 Hz in Q13/Q14; all units in Q1, Q11 and Q12.
- **Statistics:** one value per mouse and group; mean with bootstrap 95% CI over mice (10,000 resamples);
  Friedman test across groups; paired Wilcoxon tests with Holm correction.
- **Decision rule:** a group is chosen only if Friedman p < 0.05 and it differs from every other group after Holm
  correction; otherwise the answer is "no differences".

## Answers

| Q | Question (short) | Measure | Answer |
|---|---|---|---|
| 1 | Lowest firing rate | Spikes / recording duration | Area 2 |
| 2 | Highest broadband LFP power (1–100 Hz) | Welch PSD integral | Area 3 |
| 3 | Highest ripple density | Band-pass 50–240 Hz, Hilbert envelope, mean + 5 SD | No differences |
| 4 | Strongest pairwise spike interactions (100 ms) | Mean within-area Pearson \|r\| | No differences (2 ≈ 3 > 1) |
| 5 | Strongest undirected functional connectivity | Mean cross-area Pearson r (+ noise-correlation control) | Area 1 – Area 2 |
| 10 | Shortest intrinsic timescale | Autocorrelation decay, Murray et al. 2014 | Area 3 |
| 11 | Most information about variable A | Peak decoding AUC above chance, matched neurons | No differences |
| 12 | Segment where C is best decoded | 200 ms window per segment, circular-shift chance | No differences (stim→outcome ≈ post-outcome > pre-stim) |
| 13 | Highest dimensionality (stim → outcome) | Participation ratio at N = 10, Dahmen et al. 2026 | Area 1 |
| 14 | Lowest modularity (entire recording) | Δ silhouette vs shuffled baseline, N = 10, adapted from Jia et al. 2022 | No differences |

## Reproducing

1. Put the dataset in `data/` next to `code/`, one folder per mouse:
   `data/<mouse_id>/{spikes.npy, clusters.npy, brain_area.npy, lfp_1.npy, lfp_2.npy, lfp_3.npy, waveforms.npy, trial_data.csv}`.
2. Install the packages: `pip install -r requirements.txt`.
3. Run the notebooks in `code/`. Results and figures are written to `output/` (created automatically).
   Slow steps (decoding in Q11/Q12, Q13/Q14 subsampling) cache their results in `output/`; without a cache they are
   recomputed, which takes several minutes per notebook.
