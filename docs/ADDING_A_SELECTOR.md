# Adding a selector

This guide is for teammates who want to plug a new way of choosing training series into
`fredpipe`. You don't need to know how the rest of the pipeline works. You write **one Python
file**, and the pipeline handles data prep, the k sweep, training, scoring and the report.

Contents:
1. [What a selector is](#1-what-a-selector-is)
2. [The recipe](#2-the-recipe)
3. [What you are given: `SelectionInput`](#3-what-you-are-given-selectioninput)
4. [What you return: `SelectionResult`](#4-what-you-return-selectionresult)
5. [Class settings: `output_kind`, `default_params`, `views`, `n_draws`](#5-class-settings)
6. [Example 1, ranking: `lead_corr`](#6-example-1--ranking-lead_corr)
7. [Example 2, subset: `hand_picked`](#7-example-2--subset-hand_picked)
8. [Example 3, derived: `group_means`](#8-example-3--derived-group_means)
9. [Try your selector on its own](#9-try-your-selector-on-its-own)
10. [Run it in an experiment](#10-run-it-in-an-experiment)
11. [Tests, and what to do when one fails](#11-tests-and-what-to-do-when-one-fails)
12. [Optional extras: artifacts, diagnostics, cache keys](#12-optional-extras)
13. [Ground rules](#13-ground-rules)

All three examples below are complete files. They pass the contract tests and run end to end
in an experiment. To try one, copy it into `src/fredpipe/selection/`.

---

## 1. What a selector is

A selector answers one question: **which extra data goes into training alongside the target?**
(The target is the series being forecast, for example `INDPRO`, industrial production.)

It does **not** have to be a similarity measure, and it does not have to produce a ranking. Pick
the output kind that fits your method:

| kind | you return | the pipeline then | typical methods |
|---|---|---|---|
| `ranking` | existing series in order, best first | sweeps k: one run each for the top 5, 10, …; k=0 (the target alone) runs once per target as `target_only` and is shared by every ranking | DTW distance, correlation, forward-selection order |
| `subset` | a set of existing series (order means nothing) | uses the set as it is; one run per seed, no k sweep | LASSO non-zeros, OCMT, a hand-picked list |
| `derived` | **new** series you build (e.g. factors) | calls your `transform()` on all months and trains with the new columns | PCA factors, targeted factors, group averages |

The target is always included in training (column 0). You only choose the *extra* columns.

## 2. The recipe

1. Create `src/fredpipe/selection/<your_name>.py`. A bigger method can be a folder instead:
   `src/fredpipe/selection/<your_name>/` with an `__init__.py` (see `selection/dtw/`).
2. Write a class that subclasses `BaseSelector`, decorate it with
   `@register_selector("<your_name>")`, set `output_kind` and `default_params`, and implement
   `select(inp) -> SelectionResult`. For a `derived` selector, also implement `transform()`.
3. Run `pytest`. The contract tests find your selector automatically.
4. Add it to an experiment YAML under `selection.selector`, with its parameters under
   `selection.params.<your_name>`, and run `python scripts/run.py <yaml>`.

There is nothing to register by hand: `selection/__init__.py` imports every module in
`selection/` (and `selection/baselines/`) when the package loads, and the decorator does the rest.
Your selector's name must be lowercase letters, digits and underscores, and it must not be taken.

## 3. What you are given: `SelectionInput`

`select()` receives one `SelectionInput`. **Every data frame in it holds training months only.**
Validation and test months are cut off before your code runs, so you cannot leak future data
by accident.

| field | type | what it is |
|---|---|---|
| `target` | `str` | the target's mnemonic, e.g. `"INDPRO"` |
| `candidates` | `list[str]` | the series you may choose from. It never contains the target, or any series that cleaning dropped. |
| `levels` | `DataFrame` | raw levels (as published), target + candidates, monthly `PeriodIndex` |
| `transformed` | `DataFrame` | each series made stationary with its FRED-MD transformation code (tcode), with outliers removed and gaps filled. Same index and columns as `levels`. |
| `metadata` | `DataFrame` | index = mnemonic; columns `description`, `group_id` (1–8, or 0 if unknown), `group_name`, `tcode` |
| `train_start`, `train_end` | `pd.Period` | the first and last training month |
| `seed` | `int` | use it for any randomness: `np.random.default_rng(inp.seed)` |

Notes:
- `transformed` can have NaN in its first one or two months, because differencing needs earlier
  values. Handle NaN yourself (`dropna`, `fillna`, …).
- `levels` can contain zeros or negative values (interest-rate spreads, for example), so check
  before you take logs.
- If your method tunes itself (cross-validation, an information criterion on a hold-out), split
  **the training months you were given**. You never get the pipeline's validation or test data.

## 4. What you return: `SelectionResult`

```python
SelectionResult(
    kind="ranking" | "subset" | "derived",   # must equal your class's output_kind
    selected=[...],          # see below
    scores=None,             # optional pd.Series indexed by mnemonic; any meaning; must be finite
    higher_is_better=None,   # set it whenever you give scores
    clusters=None,           # optional {mnemonic: cluster_id}, for clustering methods
    diagnostics={},          # optional, anything JSON-serialisable you want to keep
)
```

What `selected` means for each kind:
- **ranking**: candidates in order, best first. It may cover only some candidates, e.g. a
  forward selection that stopped after 20. A k longer than your ranking is skipped with a
  warning. If you only have scores, call
  `ranking_from_scores(scores, higher_is_better=...)`, which sorts best first and breaks ties
  alphabetically.
- **subset**: the chosen candidates, in any order. It may be empty, which means the target alone.
- **derived**: the **names of the new columns** your `transform()` will create. The names must not
  clash with FRED-MD mnemonics, so use a clear prefix such as `PC1_MINE` or `GRPMEAN_3`.

Things the contract checks for you (see §11): the target is never in `selected`, there are no
duplicates, rankings and subsets only use candidates, scores are finite (no NaN or inf), and
everything is JSON-serialisable. Convert NumPy numbers to plain `float` or `int` in
`diagnostics` if you're unsure.

## 5. Class settings

```python
@register_selector("my_method")
class MyMethodSelector(BaseSelector):
    output_kind = "ranking"            # REQUIRED: "ranking", "subset" or "derived"
    default_params = {"alpha": 0.1}    # EVERY parameter you accept, with its default
    views = ("transformed",)           # documentation only: which view(s) you read
```

- **`output_kind`** is required. The pipeline needs it *before* running your selector to plan
  the run list: a ranking gets one run per k, while a subset or derived selector gets one run per
  seed. Returning a different `kind` from `select()` is an error.
- **`default_params`** lists every parameter. YAML values are merged over these defaults, and
  your code reads them from `self.params["alpha"]`. A parameter name in the YAML that is not in
  `default_params` is an error. This catches typos before a long sweep starts.
- **`n_draws` (stochastic selectors).** If `default_params` contains `n_draws`, the selector is
  treated as random, like `random_k`. The pipeline runs it `n_draws` times with
  `inp.seed = 0, 1, …, n_draws-1`. Each draw gets its own selection folder (`<name>-d<draw>`) and
  its own runs, and the report averages over draws. A deterministic selector should simply ignore
  `inp.seed`.
- Don't override `__init__`. If you need fitted state (for `derived`), set attributes on `self`
  inside `select()`.

## 6. Example 1: ranking (`lead_corr`)

This ranks candidates by how strongly last month's value moves with this month's target, which
is the kind of information a one-step-ahead forecast can use.

```python
"""Example RANKING selector: rank candidates by how well last month's value tracks this month's target."""

from __future__ import annotations

import pandas as pd

from fredpipe.selection.base import (
    BaseSelector,
    SelectionInput,
    SelectionResult,
    ranking_from_scores,
)
from fredpipe.selection.registry import register_selector


@register_selector("lead_corr")
class LeadCorrSelector(BaseSelector):
    """Score = |corr(candidate at t-1, target at t)| over training months. Higher is better."""

    output_kind = "ranking"
    views = ("transformed",)
    default_params = {"lag": 1, "min_overlap": 24}

    def select(self, inp: SelectionInput) -> SelectionResult:
        x = inp.transformed  # training months only, target + candidates
        y = x[inp.target]
        scores = {}
        too_short = []
        for c in inp.candidates:
            pair = pd.concat([x[c].shift(self.params["lag"]), y], axis=1).dropna()
            if len(pair) < self.params["min_overlap"] or pair.iloc[:, 0].std() == 0:
                scores[c] = 0.0  # scores must be finite: decide what "no information" means
                too_short.append(c)
            else:
                scores[c] = abs(float(pair.iloc[:, 0].corr(pair.iloc[:, 1])))
        scores = pd.Series(scores, dtype=float)
        return SelectionResult(
            kind="ranking",
            selected=ranking_from_scores(scores, higher_is_better=True),
            scores=scores,
            higher_is_better=True,
            diagnostics={"scored_zero_for_lack_of_data": too_short},
        )
```

What to notice:
- Scores cannot be NaN. A pair with too little data gets an explicit score of 0 and is listed in
  `diagnostics`, so it is easy to audit later.
- Giving `scores` and `higher_is_better` also makes the `score_threshold` cutoff work for your
  selector (for example, "keep every series with score > 0.3").

## 7. Example 2: subset (`hand_picked`)

```python
"""Example SUBSET selector: an economist's hand-picked list of series."""

from __future__ import annotations

from fredpipe.selection.base import BaseSelector, SelectionInput, SelectionResult
from fredpipe.selection.registry import register_selector


@register_selector("hand_picked")
class HandPickedSelector(BaseSelector):
    """Train with a fixed list of series (those that survived cleaning)."""

    output_kind = "subset"
    default_params = {"series": ["PAYEMS", "CUMFNS", "UNRATE", "HOUST", "T10YFFM"]}

    def select(self, inp: SelectionInput) -> SelectionResult:
        wanted = list(self.params["series"])
        # inp.candidates never holds the target or a series dropped by cleaning
        chosen = [s for s in wanted if s in inp.candidates]
        missing = [s for s in wanted if s not in inp.candidates]
        return SelectionResult(
            kind="subset", selected=chosen, diagnostics={"not_available": missing}
        )
```

What to notice:
- Filtering against `inp.candidates` matters. The target must never be in `selected`, and a
  series that cleaning dropped (too many missing months) is not available.
- A subset run records `k` as the size of the set. When `random_k` is in the experiment, the
  planner also runs it at your set's size, and the report draws your set as a point on the
  random-k band at that size. This shows whether your set beats a random set of equal size.
  (To learn the size, `--dry-run` runs your subset selector once, and caches the result.)

## 8. Example 3: derived (`group_means`)

A derived selector builds new series. It works in two steps:
1. `select(inp)` **fits** on training months (here, each series' mean and standard deviation)
   and stores what it learned on `self`.
2. `transform(levels, transformed)` receives **all months** (training, validation and test) and
   returns the new columns for every month, using only what `select()` fitted.

```python
"""Example DERIVED selector: one average per FRED-MD group, built from standardised series."""

from __future__ import annotations

import pandas as pd

from fredpipe.selection.base import BaseSelector, SelectionInput, SelectionResult
from fredpipe.selection.registry import register_selector


@register_selector("group_means")
class GroupMeansSelector(BaseSelector):
    """For each group g, the column GRPMEAN_g is the mean of that group's z-scored candidates.

    select() fits the z-score means and standard deviations on TRAINING months; transform() applies
    those fitted numbers to every month. Month t only uses month t, so the result is causal.
    """

    output_kind = "derived"
    default_params = {"prefix": "GRPMEAN_", "min_members": 2}

    def select(self, inp: SelectionInput) -> SelectionResult:
        x = inp.transformed[inp.candidates]
        self.mean_ = x.mean()
        self.sd_ = x.std().replace(0.0, 1.0).fillna(1.0)
        groups = inp.metadata["group_id"].reindex(inp.candidates).fillna(0).astype(int)
        self.members_ = {
            f"{self.params['prefix']}{g}": list(members.index)
            for g, members in groups.groupby(groups)
            if g != 0 and len(members) >= self.params["min_members"]
        }
        return SelectionResult(
            kind="derived",
            selected=list(self.members_),
            diagnostics={"members": self.members_},
        )

    def transform(self, levels: pd.DataFrame, transformed: pd.DataFrame) -> pd.DataFrame:
        cols = list(self.mean_.index)
        z = ((transformed[cols] - self.mean_) / self.sd_).fillna(0.0)  # missing → at its train mean
        new = {name: z[members].mean(axis=1) for name, members in self.members_.items()}
        return pd.DataFrame(new, index=transformed.index)
```

A derived run records `k` as the number of new columns (here, one per group). When `random_k` is
in the experiment, it also runs at that size, so the report can compare your columns with the
same number of random series.

Rules for `transform()`, all checked by the tests:
- Return **exactly** the columns named in `selected`, with the same index as the input (every month).
- **Causal:** the value at month t may only use data from months ≤ t. A month-by-month formula like
  the one above is causal. A centred moving average, a full-sample filter, or re-fitting inside
  `transform()` is not. The test scrambles every month after t and checks that your values up to
  t do not change.
- No NaN after the first `input_len` months (12 by default). Fill gaps on purpose, as above.
- Fitted state lives on `self`, and must be picklable (NumPy arrays, pandas objects and dicts are
  fine). The pipeline caches your fitted selector and reuses it in later runs.
- The tiny `example_pc1` selector in `tests/toy_selectors.py` is another derived example, a
  first principal component fitted on training months.

## 9. Try your selector on its own

Before running an experiment, you can call your selector directly on the real data. This uses
the same data prep and training-month cutoff as the pipeline:

```python
from fredpipe.config import load_config
from fredpipe.data.load import load_metadata, load_vintage
from fredpipe.data.panel import build_panel
from fredpipe.selection import get_selector, make_selection_input

cfg = load_config("configs/experiments/smoke_test.yaml")  # any experiment: gives data + cleaning settings
panel, _ = build_panel(
    load_vintage(cfg.data.vintage_path), load_metadata(cfg.data.metadata_path),
    cfg.data, cfg.cleaning, "INDPRO",
)
inp = make_selection_input(panel, seed=0)  # training months only
selector = get_selector("lead_corr")(lag=1)
result = selector.select(inp)
print(result.kind, result.selected[:10])
print(result.scores.sort_values(ascending=False).head())
```

`make_selection_input` is the **only** supported way to get a `SelectionInput` from a panel,
because it is what guarantees training months only. Don't build a `SelectionInput` by hand from
the full data.

## 10. Run it in an experiment

Write a YAML in `configs/experiments/`. Anything you leave out comes from
`configs/defaults.yaml`.

```yaml
name: my_method_indpro
data:
  targets: [INDPRO]
selection:
  selector: [lead_corr, random_k, correlation]   # compare against baselines
  params:
    lead_corr: {lag: 1, min_overlap: 24}
  cutoff: {type: top_k, k: [0, 5, 10, 20, 40, 80, all]}   # used by rankings only
seeds: [0, 1, 2, 3, 4]
```

```bash
python scripts/run.py configs/experiments/my_method_indpro.yaml --dry-run   # list the runs, train nothing
python scripts/run.py configs/experiments/my_method_indpro.yaml             # run them
python scripts/report.py my_method_indpro                                   # tables and plots
```

Where things go:
- `outputs/runs/<experiment>/selection/<target>/<selector>/` holds `selection.csv` (your
  ranking or set, with groups), `diagnostics.json` (your `diagnostics` and more),
  `group_report.csv` and `artifacts/`.
- `outputs/runs/<experiment>/<run_id>/` holds one folder per training run, with predictions
  and metrics.
- `outputs/results/results.parquet` has one row per run, across all experiments.
- `outputs/reports/<experiment>/` holds `summary_by_selector_k.csv`, `error_vs_k_<target>.png`
  and `group_mix_<target>.png`.

**Changed your selector's code? Just rerun.** The pipeline hashes your selector's source (your
one file, or every `.py` file in your selector's folder). The hash is part of the selection cache
key (under `outputs/cache/selection/`) and of every run id. So after an edit, your selection is
recomputed, your runs get new ids and are retrained, and the report uses only the new results.
Other selectors' runs are untouched. Use `--force` only if you changed code outside your
selector's files that it depends on.

## 11. Tests, and what to do when one fails

Run `pytest` (the full suite takes under a minute). The contract tests in
`tests/test_selector_contract.py` run on **every** registered selector, using a synthetic panel
of about 30 series, so yours is included without any extra work:

| test | what it checks |
|---|---|
| `test_contract` | the kind is valid and matches `output_kind`; the target is not selected; candidates only and no duplicates (ranking and subset); scores are finite; the result is JSON-serialisable |
| `test_leak` | replacing every value after `train_end` with noise leaves your result unchanged |
| `test_deterministic` | the same seed gives the same result |
| `test_derived_transform` | (derived) exactly your columns, every month, no NaN after `input_len`, and it is causal |

Run just yours with `pytest tests/test_selector_contract.py -k my_method`.

Common failures:
- **"unknown parameter(s)"**: a parameter in your YAML or code is missing from `default_params`.
- **"`scores` must be finite"**: a NaN or inf slipped in, often from a constant series
  (standard deviation 0) or too little overlap. Decide on a finite value and note it in
  `diagnostics`.
- **"declares output_kind=… but returned kind=…"**: the `kind=` in your `SelectionResult` does
  not match the class's `output_kind`.
- **Leak test fails**: your selector read something other than `inp`, for example a file on
  disk or a module-level global filled elsewhere. Use only `inp`.
- **Determinism fails**: you used randomness without `inp.seed` (the global `np.random` or
  `random`). Use `np.random.default_rng(inp.seed)`. Also, don't let the order of a `set` decide
  your output: it can change between Python sessions, so sort instead.
- **"not JSON-serialisable"**: a NumPy array or a `Period` ended up in `diagnostics`. Convert it
  with `.tolist()`, `float(...)` or `str(...)`.

## 12. Optional extras

- **`diagnostics`**: anything small you'll want later (counts, fitted coefficients, flags). It is
  saved in `diagnostics.json` and in the cache.
- **`save_artifacts(self, inp, result, out_dir)`**: write plots, matrices or CSVs into
  `out_dir` (the selection's `artifacts/` folder). It is called once per selection. The DTW
  selector uses it to save `dtw_candidates.csv` and warping-path plots.
- **`cache_key_params(self)`**: by default every parameter is part of the cache key. If a
  parameter does not change the selection (e.g. how many plots to save), leave it out, so that
  changing it doesn't trigger a recompute:
  ```python
  def cache_key_params(self) -> dict:
      return {k: v for k, v in self.params.items() if k != "n_plots"}
  ```
- **Two views**: `inp.levels` (raw) and `inp.transformed` (stationary) are always both
  available. Set `views` to say which you use. It is documentation only and changes nothing.

## 13. Ground rules

- **Only touch your own selector file(s).** Don't edit shared code in `data/`, `build/`,
  `train/` or `evaluate/` on your branch. If you need a change there, propose it to the team so
  that everyone's results stay comparable.
- **Use only what `select()` is given.** Never read data files, the internet or other experiments'
  outputs inside a selector.
- **Keep `configs/defaults.yaml` as it is** unless the team agrees to change it. Put your
  settings in your experiment YAML.
- **Every choice that isn't obvious goes in `diagnostics`** or a comment, so that someone else
  can read your results without asking you.
