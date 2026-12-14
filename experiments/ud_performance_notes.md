# UD-SMM evaluation: the performance problem and fixes

## Symptom

The Tier-1 synthetic harness (`experiments/ud_synthetic.py`) is too slow to run a
grid. On **one** base cell (`D=8, q=6, n=3000, order=3`, 9 methods) it did not
finish in **7+ minutes**, and a per-method timing probe did not get through
3 fixed-`k` SMM fits + 1 UD fit in **2 minutes**. The full OFAT grid
(~16 configs × 3 seeds × 9 methods) would take many hours to days at this rate.

The methods are **correct** — this is purely a speed problem in the discovery
and refit paths.

## Core problem

UD's discovery/scoring and the component makers are **pure-Python, per-row**
loops that scale `O(n)` per subset and `O(n × candidates)` overall, and the
harness multiplies that cost several ways. Ranked by impact:

### 1. Out-of-fold candidate scoring is per-row Python + SciPy  *(dominant)*
`OOFLogScoreCache.get` (`smm/universe_discovery.py:323-345`) computes, for each
subset, K-fold OOF log-scores with a **per-row** loop:
```python
for pos, key in zip(fold, keys):
    st = stats.get(key)
    logs[pos] = _logpdf_from_stat(np.array([y_all[pos]]), st, self.prior)[0]
```
`_logpdf_from_stat` (`:240-247`) builds arrays and calls `student_t_logpdf_np`
for a **single** value — so this is `O(n)` SciPy calls per subset. With
`max_order = order+1` and `D=8` there are `C(8,3)+C(8,4)=126` searched subsets,
i.e. ~126 × 3000 individual logpdf evaluations, before parents.

### 2. `rows_for` rescans all rows per candidate
`score_candidates` (`:632-636`) resolves a candidate cell's rows with
```python
np.asarray([i for i, k in enumerate(keys) if k == cell])
```
an `O(n)` Python scan **per candidate**. With hundreds–thousands of observed
high-order cells this is `O(n × n_candidates)`.

### 3. `batch_components` is a nested Python lookup  *(shared by SMM and UD)*
`DiscoveredUniverseMaker.batch_components` (`:432-472`) and the analogous
`SubsetMaker.batch_components` loop over **components × rows** doing `dict.get`
per cell: `O(n × M)` Python per call, invoked `K+1` times per fit (and again per
backward-deletion refit).

### 4. Backward deletion does a full refit per candidate
`_prune_universe` stage 2 (`:_fit_universe` per trial) re-runs
`crossfit_universe_components` (K makers) + a 250-epoch MAP for **each** deletion
candidate — a ~10–15× multiplier on the `backward` variant.

### 5. The harness refits discovery 3× per cell
`run_methods` fits `UD-noprune`, `UD-unused`, `UD-backward` as three independent
models, each re-running the **same** base fit + candidate generation + scoring.
Only the pruning differs, so discovery is paid 3× unnecessarily.

## Fixes

### A. Vectorize the hot loops (biggest win, no behavior change)
- **OOF log-scores (bottleneck #1):** per (subset, fold), map each held-out
  row's cell to its `(loc, scale2, df)` via a pandas `merge`/`.map` (vectorized),
  then call `student_t_logpdf_np` **once** on the whole fold array. Turns
  `O(n)` SciPy calls into a handful of numpy ops per subset (~50–200× on this
  step).
- **`rows_for` (#2):** precompute `df.groupby(list(subset)).indices` **once** per
  subset (one pass) → cell→row-index array; candidate lookup becomes a dict hit.
  `O(n × candidates)` → `O(n)` per subset.
- **`batch_components` (#3):** build a per-component pandas frame keyed by cell
  tuple and `reindex`/`merge` the batch keys in bulk instead of the nested
  Python loop. Speeds up **both** SMM and UD.

### B. Cut redundant refits (algorithmic)
- **Share discovery across UD variants (#5):** fit the base + candidates +
  scoring **once**, build the provisional universe once, then apply the three
  pruning modes to that shared result. ~3× at the harness level. (Cleanest: add a
  `UniverseDiscoverySMM.prune(mode=...)` that reuses `self._fit_universe`, or have
  the harness call the internal pieces directly.)
- **Cheap backward-deletion proxy (#4):** estimate each component's deletion loss
  **without refitting** — drop its column, renormalize the existing active
  weights, recompute validation NLL (`O(n·M)` rescoring, no Adam). Rank by proxy,
  delete the safe ones, and refit **once** at the end. Optionally warm-start the
  final MAP from the surviving logits with few epochs. ~10–15× on `backward`.
- **Reuse the base cross-fit:** the base SMM and the discovered-universe fit
  recompute overlapping fold statistics; cache per-fold cell stats.

### C. Shrink the workload (harness/grid knobs — no code change)
- `max_search_order = base_order+1` (already) and, for the grid, search only to
  the true `order` (halves the subset count vs `order+1`).
- Raise `min_support` (e.g. 8–10) and lower `max_exceptions` → fewer candidates.
- Use `candidate_strategy="frontier"` (maximal supported cells) instead of
  `all_observed`.
- Grid: `n∈{1000,2000}` base rather than 3000 (OOF cost ~linear in `n`), 2 seeds
  for the first pass, drop the `backward` variant from the full grid (run it only
  at the base cell) until (B) lands.
- **Parallelize across grid cells** with `multiprocessing` (each cell is
  independent) — near-linear with cores once per-cell cost is reasonable.

## Recommended order

1. **B-share + B-proxy** (harness shares discovery; backward deletion via
   no-refit proxy) — pure wins, likely gets a cell from >7 min to ~1–2 min.
2. **A-OOF + A-rows_for** vectorization — the core discovery speedup; targets the
   dominant cost, likely another order of magnitude.
3. Re-profile one cell; if a cell is ~seconds, run the reduced OFAT grid
   (C knobs) in parallel.
4. `A-batch_components` if SMM/UD fits are still the residual cost.

Net expected effect: 1–2 orders of magnitude, turning the grid from days into
minutes–hours. None of A/B changes the model or the results — only speed — so the
scientific comparisons are unaffected.
