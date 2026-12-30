# ml-eval-harness

A zero-dependency Python harness for grading ML code written by coding agents.
It ships with one grader, a static leakage and seed check for scikit-learn code.

## Problem: naive evals pass broken ML code

Most coding evals ask two questions: did it run, and is the metric high enough?
ML bugs pass both.

The two scripts in `tasks/sample_tabular_split` show it. `solution.py` fits the
scaler on training rows only. `examples/leaky_scaler.py` fits it on every row,
including the held-out ones. With scikit-learn's breast cancer data and seed 42,
**both print `0.9824561403508771`**. A score threshold cannot tell them apart.
Reading the data flow can.

An unseeded split fails differently: it runs and scores well, but nobody can
reproduce the number.

## Run it

```bash
uv run python -m harness.runner --task sample_tabular_split
```

Grade another file:

```bash
uv run python -m harness.runner --task sample_tabular_split \
  --submission tasks/sample_tabular_split/examples/leaky_scaler.py
```

Exit code `0` is a pass, `1` a fail, `2` a harness or usage error.

With Docker:

```bash
docker build -t ml-eval-harness .
docker run --rm ml-eval-harness
```

## Telemetry

Output for the leaky example:

```json
{
  "task": "sample_tabular_split",
  "submission": "leaky_scaler.py",
  "submission_sha256": "23b7591ec05738ae1cdee86e7e2e857119babd527bad042bc3054c1f6acc439c",
  "grader": "leakage_check",
  "passed": false,
  "findings": [
    {
      "rule": "fit-before-split",
      "line": 12,
      "message": "preprocessor .fit_transform() runs before train_test_split"
    }
  ],
  "seed": 42,
  "runtime_ms": 1.041,
  "tokens": null
}
```

- `seed`: the fixed `random_state` found in the submission (a list if several).
- `runtime_ms`: grading time, not training time.
- `tokens`: the harness calls no model, so this is `null` unless you pass
  `--tokens N` from your agent loop.

## Anti-reward-hacking notes

| Attempted shortcut | Grader response |
|---|---|
| Delete the split so nothing can happen "before" it | `no-split` |
| Split first, then fit on the full `X` anyway | `fit-on-non-train-data` |
| Fit on the test split | `fit-on-non-train-data` |
| Rename the import (`StandardScaler as Z`) | still detected |
| Hide the scaler inside a `Pipeline` | still detected |
| Use `scale()` or `minmax_scale()` instead of a scaler class | still detected |
| Create the scaler with `.fit(train)`, then refit on everything | `fit-on-non-train-data` |
| Reassign a training variable to full data | `fit-on-non-train-data` |
| `random_state=None` | `unseeded-randomness` |
| Submit code that does not parse | `unparseable` |

Design rules:

- **Fail closed.** If the grader cannot prove a fit uses training data, it fails.
- **Never execute the submission.** It cannot patch the grader or print a fake result.
- **Hash every submission** so a report can be tied to the file that was graded.

## Known limits

This is a small static check, not a proof. A passing result means none of these
rules fired. It does not catch:

- statistics computed by hand with NumPy or pandas;
- transformers outside the list in `leakage_check.py`, or ones built by factories;
- data flow through containers, function returns, or other files;
- temporal or group leakage;
- `random_state` supplied through `**kwargs`, or a function parameter that the
  caller sets to `None`.

It can also reject correct code, for example when the split result is kept as a
list and indexed. It does not check that the model solves the task.

## Layout

```
harness/runner.py                 CLI and telemetry
harness/graders/leakage_check.py  AST grader
tasks/sample_tabular_split/       task, reference solution, two broken examples
tests/test_harness.py             unit and evasion tests
```

Tests: `uv run python -m unittest discover -s tests -t .`

MIT licensed.
