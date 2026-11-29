# Phase 3.3: Controlled software-energy calibration

## Purpose and status

The calibration runner is an explicit, offline research tool. It is not called
by `/train`, does not write normal experiment history, and does not activate a
software-energy calibration during a training run. Normal telemetry uses
Windows EMI/RAPL first and an accepted, machine-matching calibrated process-CPU
estimate only when EMI/RAPL is unavailable. If no valid record is available,
energy is reported as unavailable. CodeCarbon is not used as a normal-training
energy fallback. CodeCarbon remains installed and its source implementation
remains available for explicit injection and later emissions work. CodeCarbon
is not used during calibration.

Windows EMI exposes an Intel RAPL CPU package-energy counter. That is a
hardware measurement for the package, not direct process energy and not
whole-laptop or outlet energy. The software calibration estimates the marginal
energy attributable to current-process CPU activity under controlled
conditions; it must not be described as a direct hardware measurement.

## Model and scope

The registered predictor is a zero-intercept least-squares model:

```text
estimated process-attributed CPU energy (Wh)
    = beta_cpu (W) * current-process CPU seconds / 3600
```

`beta_cpu` is learned only from valid Windows EMI observations. No default
wattage, CodeCarbon TDP, or global average is available in the implementation.
Process CPU time is read from the current process's user-plus-system CPU-time
counter. A detected child process, missing CPU time, invalid EMI interval, or
adjusted target at or below the empirical noise floor excludes the observation.

For each workload, the target subtracts the idle package-energy rate measured
in a duration-matched idle interval:

```text
adjusted energy
    = workload RAPL package delta
      - (idle package delta / idle interval seconds) * workload seconds
```

Negative or noise-floor-level adjusted values are excluded, never clamped.
The output scope is `process-attributed CPU energy (calibrated estimate)`.
Package energy still includes operating-system and other package activity;
the idle adjustment is an empirical attribution method, not physical
per-process metering.

## Calibration protocol

The Windows-only command uses the existing validated EMI package-counter reader
directly. The default experiment uses six deterministic, in-process workload
families—integer arithmetic, floating-point trigonometry, hash chaining,
sorting, byte compression, and matrix-row arithmetic—with ten repetitions per
family and ten seconds per interval (minimum five seconds). Each workload has
its own idle interval; idle energy is scaled by its measured duration to the
workload's measured wall duration.

Ten paired idle controls estimate a noise floor as the 95th percentile of
absolute paired idle-rate differences, scaled to one workload interval. The
study artifact retains those idle-control rates and each observation's idle
baseline energy, duration, rate, expected idle energy, workload package delta,
process CPU-time delta, and adjusted target. The deterministic complete-family
split is fixed before data collection:

- Fit: `integer_arithmetic`, `float_trigonometry`, `hash_chain`, `sort_batches`
  (40 runs).
- Held-out validation: `byte_compression`, `matrix_rows` (20 runs).

No repetitions from a family cross the split. Every raw observation, including
exclusions and reasons, is written to a machine-local study artifact separately
from normal application training/results.

The runner samples the process child list every 20 ms during workloads and
fails closed if the child monitor errors or detects a child. The registered
workload functions themselves are in-process and do not request child workers.

## Acceptance and persistence

Only a study with at least 60 valid runs (40 fit, 20 validation) is evaluated.
Validation families remain untouched during fitting. The validation acceptance
criteria are:

- normalized MAE at most 20%;
- median absolute percentage error at most 20%;
- 90th-percentile absolute percentage error at most 40%;
- R-squared at least 0.80 when validation variance exceeds the implementation's
  empirical noise-floor variance (`noise_floor_wh ** 2`);
- every validation process-CPU-time input lies within the fit range;
- absolute mean relative residual bias for each validation family is at most
  20%;
- finite positive coefficient and finite nonnegative predictions.

Validation thresholds are not tuned from the held-out results. A failed or
incomplete study writes its raw artifact but does not replace the active
calibration record. A passing record is atomically written under
`%LOCALAPPDATA%\\BudgetAwareAutoML\\calibrations\\active.json`; it is bound to
the machine/CPU and records the coefficient, units, sample/family split,
empirical noise floor, validation metrics, scope, methodology, timestamp, and
raw-study reference.

## Integration boundary

The active collector order is Windows EMI/RAPL, then the calibrated current-
process CPU estimator. EMI/RAPL remains authoritative; it is selected whenever
available. The estimator loads only the accepted `active.json` record from the
machine-local calibration directory, checks exact machine metadata and the
validated process-CPU-time range, and never fits or calibrates during normal
training. It uses only current-process CPU time and fails closed if a child
process is detected or child monitoring fails. Child processes are polled every
20 ms, so very short-lived children between polls remain a limitation; the
estimator does not claim support for child-process workloads. If neither source
can return valid energy, energy is unavailable.

The estimate remains process-attributed CPU energy, not direct hardware
measurement: its calibration target is idle-adjusted RAPL package energy.
CodeCarbon's CPU-energy estimate is not part of the active energy path and must
not enter energy or search results. The dependency and
`CodeCarbonEnergySource` remain available but are not used for carbon
calculation. Carbon-equivalent reporting uses only the existing energy records
and an explicitly configured emission factor; it does not query live grid
intensity and does not change energy measurement or selection.

### Configured carbon-equivalent reporting

The backend optionally reads `CARBON_INTENSITY_VALUE`,
`CARBON_INTENSITY_UNIT`, `CARBON_INTENSITY_SOURCE`, and
`CARBON_INTENSITY_REGION`. The value must be finite and non-negative, and the
unit must be explicitly set to `gCO2e/kWh` or `kgCO2e/kWh`. Source is a
descriptive provenance label (defaulting to `environment_configuration` when
a value is configured); region is optional. No default intensity or live
electricity-grid lookup is used.

All current energy records use watt-hours (`Wh`). Carbon reporting converts
`Wh` to `kWh`, normalizes the configured factor to `gCO2e/kWh`, then calculates:

```text
carbon_gco2e = energy_wh / 1000 * carbon_intensity_gco2e_per_kwh
```

The output unit is `gCO2e`. Each carbon record preserves its scope, configured
factor and source, underlying energy value/unit/status/source/scope/method, and
the unavailable reason where applicable. Hardware-measured or
calibrated-estimated energy remains distinguishable; carbon is a calculation
based on that input, not a direct emissions measurement. Missing energy or
intensity produces a null value with `unavailable` status; a genuine zero
energy value produces zero emissions.

The `/train` result and best-effort MLflow run include separate run-level,
FLAML aggregate-search, and selected-candidate carbon records where their
underlying energy exists. Optuna fidelity-stage records include carbon only
when that stage has energy. Final-refit energy is not separately measured, and
run-level energy is not a candidate-level value. The existing MySQL history
schema has no corresponding energy field, so it remains unchanged and does not
fabricate carbon values for older runs. Carbon is reporting only and is not an
objective in Pareto analysis or contribution selection.

The `/train` `comparison` payload normalizes existing trainer output for a
dashboard: run/task/split identity, validation and held-out test metrics,
budget and run-level resource summaries, a FLAML-selected model record when its
validation score is available, and one candidate record per observed Optuna
fidelity stage. Candidate leaderboard order is explicitly display-only
and uses validation score descending. It does not alter FLAML/Optuna search,
Pareto analysis, or final selection. Stage carbon is copied from the Stage 1
trainer result; the API does not recalculate emissions. The Pareto report
includes the existing eligible, frontier, dominated, and excluded candidate
records; no frontier is reconstructed from test metrics. Application history
continues to expose only persisted summary fields, with unavailable/null
energy and carbon for records that lack those measurements.

## Phase 3.3.5: quality-versus-energy Pareto analysis and contribution selection

The optimizer's Pareto analyzer consumes Optuna trial histories or
fidelity-stage records. It does not change training, promotion, or pruning.
In contribution mode it now supplies the actual final model-selection
candidates. Each candidate is one Optuna trial at one fidelity stage; the
primary frontier is limited to completed, within-budget high-fidelity (100%
resource) stages.

Within a compatible provenance group, predictive quality is maximized
(validation Accuracy for classification or validation R-squared for regression)
and stage energy in Wh is minimized. The training budget is a constraint, not
an objective. The analyzer uses validation records only; held-out test results
remain reserved for post-selection final evaluation.

Measured Windows EMI/RAPL package-domain energy and calibrated process-energy
estimates are analyzed separately. Candidates with incompatible task, split,
metric, fidelity, measurement boundary, source, scope, measurement type, or
compatible method are placed in separate provenance groups. FLAML's aggregate
search energy is not a candidate-level Pareto point. Failed, pruned,
incomplete, out-of-budget, or otherwise ineligible candidate stages are
reported with explicit exclusion reasons rather than silently discarded.

Quality and energy tolerances are explicit absolute, experiment-level
methodological parameters. Both default to zero (exact comparisons); the
Optuna promotion tolerance is not reused as a Pareto tolerance. Exact ties
remain non-dominated. Contribution final selection requires one compatible
energy-provenance stratum; if eligible candidates span multiple incompatible
strata, selection fails rather than comparing them or imposing a source
preference. When a single stratum has multiple frontier candidates, the
deterministic winner is the highest validation quality, then lowest energy on
an exact quality tie, then lowest Optuna trial number on an exact quality and
energy tie. This tie-breaking is restricted to frontier candidates.

The final contribution path is:

1. FLAML discovers the promising model family and corresponding search space.
2. Optuna searches that family using the existing 25% / 50% / 100% fidelity
   ladder and promotion policy.
3. Comparable, completed high-fidelity candidates are analyzed using
   validation quality and stage energy.
4. The deterministic Pareto policy selects exactly one frontier candidate.
5. Only that candidate is refit on the existing training split, then evaluated
   on the held-out test split.

FLAML does not make the final contribution-mode model decision. If no eligible
energy-aware high-fidelity candidate exists, or eligible candidates span
incompatible provenance strata, contribution selection fails explicitly; it
does not fall back to FLAML. The research runner selects FLAML-only final
selection with the explicit per-trainer baseline mode; application runs use
proposed mode independently of process environment settings. Held-out test
results are never used in selection or frontier construction. Energy remains
unavailable when no valid source/provenance is available; unavailable values
are not zero. This is the final contribution-mode selection architecture.

## Phase 3.3.6: research reporting integration

The pure reporting API consumes an existing Pareto analysis result; it does
not rerun candidate eligibility or dominance. Its JSON-compatible summaries
account for considered records, eligible and excluded candidates, exclusion
reasons, and provenance strata. Per-stratum reporting includes eligible,
frontier, and dominated counts; frontier candidates; best validation-quality
candidates; and lowest-energy candidates.

Trade-off queries use observed eligible candidates only. Quality at an energy
budget selects the best validation quality among candidates at or below that
budget; energy at a quality target selects the minimum energy among candidates
meeting or exceeding the target. Ties are retained, and no interpolation is
performed. A query with no matching candidate returns an explicit `no_match`
status rather than an estimated value. Results remain separated by task,
validation split and metric, fidelity, measurement boundary, measurement type,
energy source, scope, and compatible method.

The comparison helper accepts two already-produced analyses, labeled baseline
and contribution. It requires the same fidelity and tolerance methodology,
reports aggregate accounting alongside provenance-matched stratum results,
and does not claim statistical significance. Unmatched strata remain
separately identified; their values are not compared. This reporting helper
remains an in-memory utility; the trainer uses the same Pareto analysis result
for contribution-mode final selection and records the summary in MLflow.

Keep the three reporting layers distinct:

- **Candidate-level Pareto analysis:** Optuna fidelity-stage validation quality
  and same-stage energy remain available for standalone research analysis and
  historical V6 reporting.
- **Live contribution selection:** post-search model selection uses validation
  quality and candidate-fidelity-stage carbon. Energy remains attached as the
  underlying measured or calibrated-estimated evidence. Selection requires a
  configured, finite, strictly positive intensity and one compatible energy
  and carbon provenance stratum; unavailable carbon never falls back to energy.
  With the same positive intensity for every candidate, carbon and energy are
  strictly order-equivalent, so the frontier and selected candidate ordinarily
  match energy-based selection. This objective relabeling does not itself
  demonstrate lower emissions.
- **Workflow-level energy reporting:** existing aggregate FLAML search energy
  and complete-workflow `resource_telemetry.energy_wh`; these are not
  candidate-level Pareto points. The run-level telemetry energy is the
  baseline-versus-contribution workflow energy measure, with its status, source,
  scope, method, and measured/estimated type retained separately from candidate
  stage energy.
- **Final held-out evaluation:** test metrics are evaluated only after
  selection and are not inputs to Pareto analysis or trade-off queries.

The existing MLflow run also stores `research/run_manifest.json`, which records
the dataset content hash, split and seed, requested budget and mode, optimizer
and Pareto configuration, selected candidate, run- and candidate-level energy
provenance, and non-sensitive software/hardware environment metadata. These
research details remain outside the MySQL application-history schema.

Research reports retain task, metric, split identity, fidelity, measurement
boundary, energy type/source/scope/method, and the declared quality and energy
tolerances. Tolerances default to zero in the analyzer and must be predeclared
for an experiment. Historical V6 artifacts retain their recorded
quality-plus-energy objective; they are not rewritten or reinterpreted as
carbon-selected results. Live carbon selection records the configured
intensity and candidate-stage scope separately from run-level, FLAML aggregate,
and final-refit accounting.
