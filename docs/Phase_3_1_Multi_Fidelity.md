# Phase 3.1: Multi-Fidelity Budget Allocation

## Motivation

Optuna trials no longer all spend the full estimator training resource.
Configurations that do not compare well on the existing validation split stop
early, leaving more of the remaining global budget available for competitive
configurations. The held-out test split is not read by the optimizer.

## Split-first preprocessing and evaluation

The API's `/preprocess` step validates and stages the uploaded raw CSV; it does
not fit learned transformations. Training first separates the target and
deterministically creates the 80/10/10 train/validation/test splits. The
preprocessor is then fitted on training features only and reused unchanged to
transform all three feature splits. FLAML and Optuna use the transformed
training and validation splits, and the held-out test split is evaluated only
after model selection. An Optuna-selected model is refitted on transformed
training data only, using the same fitted preprocessor for inference.

All learned preprocessing parameters are fitted exclusively on the training
split. Validation data is used only for model selection/optimization, and the
test split remains untouched until final evaluation.

## Optimizer module layout

The `automl.optimizer` package preserves the existing import facade while
organizing the implementation by responsibility:

| Module | Responsibility |
| --- | --- |
| `core` | Optuna study orchestration and fidelity-stage execution |
| `model_families` | FLAML family mapping, estimator creation, and label adaptation |
| `search_spaces` | Family-specific Optuna parameter suggestions |
| `fidelity` | Resource levels, promotion, and trial summaries |
| `refit` | Final estimator construction and fitting |
| `config` | Optuna environment configuration |

The trainer owns the preprocessing lifecycle: it fits the canonical
`automl.preprocessor.DataPreprocessor` on training features and passes the
transformed train/validation data to FLAML and Optuna. The optimizer accepts
already-preprocessed features only and does not create, fit, or transform a
preprocessor during tuning or final refitting. Direct optimizer callers must
provide prepared features.

## Fidelity and model resources

The optimizer uses low, medium, and high levels at 25%, 50%, and 100% of each
trial's sampled full resource, respectively. Values are rounded up to a
positive integer:

| FLAML family | Training resource |
| --- | --- |
| `lgbm` / LightGBM | `n_estimators` |
| `xgboost`, `xgb_limitdepth` | `n_estimators` |
| CatBoost | `iterations` |
| Random Forest, Extra Trees | `n_estimators` |
| SGD | `max_iter` |
| L1 Logistic Regression | `max_iter` |

These parameters are already part of the supported families' search spaces.
The high-fidelity candidate and final refit retain the full sampled resource.

## Promotion

At low and medium fidelity, a trial is promoted when its validation score is
at least the median score of earlier trials evaluated at that same fidelity.
The first candidate at a level is promoted because no comparison exists; ties
are promoted. A candidate below the threshold is marked pruned and does not
consume the next resource level. A trial is complete only after high-fidelity
evaluation.

### Phase 3.2 promotion refinement

The median rule is wrapped in the deterministic `median_with_tolerance` policy;
the multi-fidelity strategy and median comparison are unchanged. The score
threshold is the same-fidelity median minus `1e-8`, which protects against
floating-point noise while retaining ties. The policy requires one prior
same-fidelity score before applying the median threshold. When no such score
exists, the candidate is promoted instead of being pruned. Both supported
metrics are higher-is-better: Accuracy for classification and R² for
regression.

The global monotonic deadline takes precedence over a score-based promotion.
If a fit completes after the Optuna deadline, or the next stage is not
estimated to fit before it, no further stage is started. The trainer also
retains its final-refit reserve and does not use the held-out test split for
promotion or model selection.

Where an estimator exposes a reliable fitted resource count, trial history
records its actual count, the candidate's sampled full-fidelity count, and
the non-negative difference as estimated resource saved for that stage.
Unobservable counts remain unavailable; these are resource-count estimates,
not measured time or energy savings. MLflow summarizes stopped and promoted
candidate counts and candidate stop rate. It logs estimated saved-resource and
resource-avoidance metrics only when resource observations exist. A candidate
is counted as promoted if any fidelity stage promoted it; a candidate that
later stops can therefore count as both promoted and stopped.

## Monotonic budget and stopping

The monotonic training deadline starts when `/train` begins and includes data
loading, splitting, train-only preprocessing, search, refit, held-out
evaluation, telemetry, result persistence, and MLflow finalization. Synchronous
telemetry and estimator operations count against this same deadline.

The explicit per-trainer baseline mode allocates the remaining budget after its
final-refit reserve and a deterministic FLAML synchronous-overrun margin to
FLAML. That margin is 20% of the requested budget, capped at 5 seconds. For
contribution runs with budgets of at least 30 seconds, FLAML receives 10% of
the requested budget at 30 seconds, ramps linearly to a 60% cap at 60 seconds,
and keeps that cap for larger budgets. Its available time is further reduced by the
remaining global deadline, final-result reserve, candidate-search reserve,
selection/search safety reserves, and a FLAML-overrun margin. The candidate
reserve is at least 6 seconds for a complete contribution-candidate attempt
(or the larger configured/per-trial minimum); the overrun margin uses the
existing 20%-of-budget rule capped at 5 seconds. Any remaining time is passed
to Optuna, whose trial limit adapts to the available window. This policy
reserves room for the complete low/medium/high candidate path rather than only
the first fidelity stage; it does not assign a fixed number of seconds to
FLAML. When the resulting FLAML window is below 5 seconds, the seed search is
restricted to LightGBM so that FLAML does not start an uninterruptible slow
learner fit that consumes the candidate/refit reserve.

The trainer reserves between 0.25 and 5 seconds (10% of the budget, capped)
for final refit and between 4 and 5 seconds for finalization at budgets of at
least 30 seconds. Optional MLflow model serialization is skipped unless more
than 20 seconds remain before the global deadline; run metadata and the
research manifest are still logged. Optuna's deadline is the earlier of its
timeout and the global deadline minus those reserves and the Pareto-selection reserve. Before each fidelity fit, the optimizer checks
the time remaining against an estimated stage duration. Estimates use the median
duration of prior same-level fits with a 25% margin; when scaling from an
earlier level they scale by resource count with a 25% margin. Before an
observation exists, the estimate is that level's share of the estimated
aggregate fidelity resource per requested trial, with a 10 ms minimum.

If the next stage is not estimated to fit, the trial is marked
`budget_limited` and no next stage or trial is started. An Optuna winner is
refitted only if the global time remaining meets both the configured final
reserve and 1.5 times the observed high-fidelity duration (when available);
otherwise contribution selection fails explicitly. `optuna_budget_status`
describes whether tuning reached or crossed its earlier, reserve-protecting deadline, and
`optuna_budget_exceeded` indicates whether a fidelity operation crossed it.
These fields are distinct from `budget_status` and `budget_exceeded`, which
report whether total training compute crossed the requested global budget. A
skipped stage or final refit can therefore be reported without falsely
claiming the global budget was exceeded. In contribution mode, the final model
is selected from the exact-tolerance Pareto frontier of eligible, comparable
high-fidelity Optuna candidates using validation quality and candidate-stage
carbon; energy remains available for reporting. The held-out test score is
never part of candidate promotion or selection. The research runner selects
FLAML-only behavior by passing baseline mode to the trainer; application runs
use proposed mode independently of process environment settings.

Estimator `.fit()` calls are synchronous and cannot be safely cancelled in
progress. The implementation checks immediately before each fit and after it
returns, records stage duration and whether its deadline was crossed, then
prevents further search or refit as appropriate. An unexpectedly slow fit may
therefore exceed the compute budget; this is reported rather than hidden.
Held-out evaluation is timed separately and does not change `budget_status` or
`budget_exceeded`. `training_compute_time` ends after search and final model
fitting/refit; `total_elapsed_time` includes held-out evaluation. Database/report
writes and MLflow tracking happen after the timed training section.
`end_to_end_elapsed_time` includes the trainer's persistence and tracking work,
while the `/train` response's `api_elapsed_time` covers route
processing through result construction. Both can exceed `training_time`, and
neither is a hard real-time guarantee or includes response serialization and
network delivery.

## Evidence and persistence

The existing MLflow run records the strategy, levels, promotion policy,
tolerance, minimum comparison count, counts by fidelity, multi-fidelity
summary metrics, and `optuna/multifidelity_trial_history.json`. Trial entries
include the model family, reached fidelity, per-stage validation scores and
durations, allocated/observed resource counts, promotion decisions, and stop
reason. This detail is not added to the `/train` contract or MySQL history
schema.

## Limitations

Duration estimates are approximate and the current estimator `.fit` calls are
synchronous, so an unexpectedly slow first fit cannot be interrupted in the
middle of a stage. Stage guards prevent knowingly starting a stage whose
estimated cost exceeds the remaining search time, but cannot provide a strict
real-time kill guarantee for every estimator and dataset. Energy provenance,
configured-factor carbon reporting, and Pareto analysis were implemented in
later phases. Stage 3 changes the live contribution selector to validation
quality plus candidate-stage carbon; this Phase 3.1 design and historical V6
results retain the quality-plus-energy objective.
This phase itself does not establish ablations or evidence for the broader
capstone contribution. Early stopping is a search-efficiency
mechanism and does not guarantee better final accuracy or generalization.
