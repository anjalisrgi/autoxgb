# Changelog

All notable changes to AutoXGBoost will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

First public release. The PyPI distribution is `autoxgboost`; the import
package and the command stay `autoxgb`.

### Migrations
<!-- For each schema change list the version transition, affected data and upgrade notes. -->
- Studio schema 0 → 1 converts managed dataset and model paths to paths relative
  to the data directory on start-up. [Back up before upgrading](docs/upgrading.md).

### Added

- Pre-fit `missingness_proxy` leakage check in `autoxgb.governance.check_leakage`
  to flag columns whose missingness indicator separates a binary target above
  `proxy_warning` / `proxy_error` (#132).
- Governed experiments for agent-driven modelling (`autoxgb.governance`): an
  append-only JSON-lines ledger that counts every fit, trial and leakage check
  with a data fingerprint, feature list and metrics; a sealed out-of-time holdout
  that refuses evaluation until a single recorded unseal; pre-fit leakage checks
  (label copies and proxies, post-dated columns, identifiers, row counters)
  returned as structured findings; and model cards and inventory records with a
  governance section. A separate MCP server, `python -m autoxgb.governance.mcp`,
  exposes them as tools. See `docs/ai-native.md`.
- Export a workspace model inventory with `autoxgb inventory MODEL_ID --json`,
  `Workspace.inventory` or the `inventory` MCP tool. Workspace monitoring and
  comparisons now save aggregate evidence for the inventory (#122). The export
  filters credential-like names and non-numeric metrics, and uses null for
  invalid metadata, time windows, calibration values, monitoring reports and
  comparison fields. It also filters camelCase credential names and provider
  keys, checks calibration ranges and interval ordering, and omits monitoring
  evidence with more than 100 score PSI values.
- Compare two binary classifiers on one holdout with paired intervals, realised alert budgets and an optional logistic benchmark in the CLI, workspace and MCP.

- Report binary holdout metrics by group on model cards and in the training
  report. Evaluation-only columns stay out of the features, and small groups
  are excluded from both the tables and comparisons.
- Compare scores and numeric inputs with the development sample using
  `autoxgb monitor`, `Workspace.monitor` or the `check_stability` MCP tool (#36).
- Set monotone constraints by numeric feature name in the trainer, sklearn
  estimators, CLI, workspace and MCP. Model cards show the directions (#34).
- Binary holdout Brier scores and reliability tables. Optional sigmoid or
  isotonic calibration uses walk-forward predictions and survives save/load
  and MLflow export. ONNX rejects calibrated models (#33).
- Report precision and recall at alert budgets for binary models. The fraud
  template selects a prediction cutoff from training folds and records the
  resulting alert rate on the holdout.
- Show holdout score bands for binary classifiers on workspace model cards,
  with cumulative class shares and KS at each band boundary.
- Add opt-in JSON results for the train, validate and forecast CLI commands.
- Document the supported versions, public interfaces and deprecation policy.
- Check that source changes have an Unreleased entry unless labelled `skip-changelog`.
- Include limitations on standalone model cards, flag reused tuning data and link
  [model review and reproducibility](docs/model-risk.md) from generated cards.
- Add an offline scikit-learn Pipeline example with chronological validation
  and class probabilities for later rows.
- Keep [walk-forward scores for every trial](docs/time-series-validation.md#backtest-overfitting)
  and report the probability of backtest overfitting when the search is large enough.
- Choose the tree count inside each walk-forward training window with optional
  [early stopping](docs/time-series-validation.md#early-stopping-within-folds).
  The model card records the final count and any skipped inner splits.
- Opt in to pruning weak trials across tuning folds. Set XGBoost threads and
  device independently of Optuna trial concurrency in Python, the CLI, the
  scikit-learn estimators and MCP. See [tuning controls](docs/time-series-validation.md#tuning-controls).
- Studio adds a storage readiness check, request IDs and opt-in Prometheus
  metrics. Studio and MCP can emit structured JSON logs for requests and
  training jobs. See [observability](docs/observability.md).
- `ConversationalAssistant` can call OpenAI-compatible servers, Azure OpenAI
  and Amazon Bedrock. The `gpt4` and `claude` options now call the selected
  model too. [Choose a model explicitly](docs/integrations.md#conversational-assistant)
  to send the current message. Studio and the default Python assistant stay local.
- `autoxgb backup` and `autoxgb restore` move Studio data between directories.
- Check saved model bytes before loading. Training writes a SHA-256 digest and,
  with `AUTOXGB_MODEL_SIGNING_KEY`, an HMAC signature. Storage backends and
  MLflow keep the companion files alongside the model.
- Record training versions, seed, Git revision and data fingerprint in saved
  models, model cards and workspace metadata. Loading a model warns if the
  AutoXGBoost or XGBoost major or minor version has changed.
- Opt into `cv="purged_kfold"` for overlapping labels. The model card reports
  purged and embargoed rows per fold and flags training on later observations.
- Use an elapsed gap such as `gap="1D"` before each walk-forward test window
  and the holdout, even when dates are missing. Integer gaps keep their units.
- Set `entity_column` for walk-forward validation to exclude IDs seen in each
  test window from its training data. Model cards show the exclusions.
- Opt into `split_by="period"` to keep each timestamp together in walk-forward
  folds and the final holdout. The gap then counts observed timestamps.
- Regression tests for CLI version output, training input errors, and one-trial training.
- **Walk-forward validation in `AutoXGBTrainer`.** `time_column`, `n_splits` and `gap`
  give expanding-window folds with per-fold preprocessing and an out-of-time holdout.
  Results are in `walk_forward_results` and `validation_info`. Also new:
  `metric=` selects the optimisation target, and `log_loss` is reported.
- CLI `train` options `--time-column`, `--n-splits`, `--gap` and `--metric`, plus a fold table.
- **MCP server** (`autoxgb mcp`, `autoxgb-mcp`) on the official MCP Python SDK, with
  stdio and streamable-HTTP transports. It has 10 tools, job-based training with progress,
  resources, a prompt, a workspace directory and an optional data-directory allowlist.
  `mcp/server.json` is included for the MCP registry.
- `autoxgb.sklearn.AutoXGBClassifier` / `AutoXGBRegressor`.
- `autoxgb.integrations.mlflow.log_to_mlflow` (a pyfunc that takes raw frames, per-fold
  metrics and the model card) and `autoxgb.integrations.onnx.export_onnx`.
- `autoxgb.datasets`: runtime downloaders for UCI credit default and FRED Treasury yields.
- Compare tuning and later scores in a [walk-forward study](research/selection-bias/README.md)
  using weekly Treasury yields and synthetic credit applications.
- Examples: a walk-forward rates study, a credit-default notebook, and OpenAI Agents SDK and
  LangChain MCP clients.
- Studio: a time-column field, live Optuna progress, a walk-forward fold table, SHAP on
  held-out rows, and model-card generation and download (`GET /api/experiments/{id}/model-card`).
- Examples `credit_scoring.py` and `fraud_detection.py` run the finance templates end to
  end (walk-forward on a time column, out-of-time holdout, SHAP reason codes, alert-budget
  precision/recall, model card). Both are smoke-tested in CI.
- Studio Models view: activate, download the `.pkl` (`GET /api/models/{id}/download`) and
  test-score JSON rows; `POST /api/models/{id}/predict` returns class probabilities.
- CI workflow (tests, lint, mypy, package build with `twine check`, Studio type-check and
  build) and a release workflow that publishes to PyPI by trusted publishing on `v*` tags.
- `SECURITY.md`, `CODE_OF_CONDUCT.md`, issue and pull request templates, Dependabot for
  Actions and npm, and screenshots.

### Security
- **The Studio API accepted cross-site requests from any web page** (#11). It sent
  `Access-Control-Allow-Origin: *` with credentials allowed, so any site open in the
  user's browser could list, download, upload and delete Studio data while `autoxgb serve`
  was running. The API now refuses (403) browser requests whose `Origin` is not the
  Studio's (`http://localhost:3000`, `http://127.0.0.1:3000`) or the API's own, including
  form posts and WebSocket handshakes that CORS alone does not stop, and no longer allows
  credentials. When bound to loopback (the default) it also rejects `Host` headers other
  than `localhost`, `127.0.0.1` and `::1`, which blocks DNS rebinding. Use
  `autoxgb serve --cors-origin URL` (repeatable) or `AUTOXGB_CORS_ORIGINS` to allow another
  origin, and `AUTOXGB_ALLOWED_HOSTS` to change the Host check. A wildcard origin is refused.

### Fixed
- **`fit_temporal(use_walk_forward=True)` now runs the walk-forward folds** (#50).
  It built a `WalkForwardValidator` and never ran it, so forecasts carried no
  out-of-sample metrics. Each fold now refits a fresh forecaster on past rows
  only and scores its test window; per-fold MAE, RMSE, sMAPE and MASE land in
  `walk_forward_results`, and `autoxgb forecast` prints the fold table.
- A missing time column now raises an error instead of silently switching to
  a shuffled holdout. The CLI lists the available feature columns (#26).
- Studio model cards distinguish categorical and numerical input columns from
  features after encoding. New experiments record the fit duration and store
  completion times in UTC. Older cards omit unmeasured durations (#40).
- **Regression tuning with `metric="r2_score"` scored every trial -inf** (#25).
  `evaluate_regression` returned the key `r2`, so the trainer never found
  `r2_score`. It now returns both names. An unknown metric name also raises
  `ValueError` listing the valid choices, before any training, instead of
  tuning on nothing.
- **Random-holdout mode tuned on the holdout it reported.** Optuna selected
  hyperparameters on the same 20% holdout whose metrics were then shown, which biases them
  upwards. It now tunes on an inner split of the training rows, and the holdout is scored
  once. If there are too few rows to split, the validation description says the metrics
  are optimistic. Walk-forward mode was not affected.
- **Forecasting leaked the target into its own features.** Rolling statistics and EMAs
  on row t included y_t, and the STL trend/seasonal/residual features summed to y_t
  exactly. These features now use values up to t-1 only, and STL components are no longer
  features. `TemporalForecaster.predict` now builds features with the training transform;
  previously a separate code path zeroed 21 of 53 features, and forecasts could fall
  outside their own intervals. Forecast dates follow the data's spacing, and
  `autoxgb forecast` writes them to `forecast.csv`.
- Model cards printed zero confusion-matrix counts as `0.0000`, and the walk-forward
  heading ran into the list above it.
- The fraud template ignored `transaction_time` when it was a string, as it always is when
  read from CSV.
- Studio: the Models view used fields and API calls that did not exist (42 TypeScript
  errors across Models, Chat and Pipelines), the sidebar never highlighted the active
  page, and `PATCH /api/models/{id}/active` ignored the JSON body the UI sent.
- Categorical imputation crashed (`ValueError: 2`). Multiclass targets and non-0/1
  labels (such as -1/+1 or strings) now work.
- `TimeSeriesSplitter` with `gap` produced too few folds.
- Forecasting on short series dropped every feature.
- The Studio UI sent camelCase fields, so the API rejected new experiments (422).
  Experiment detail failed to parse metrics.
- `autoxgb forecast` failed because `pandas` was used before it was imported. `autoxgb worker` imported a module that does not exist (the command was removed).
- Importing `autoxgb.api.server` no longer creates `data/autoxgb.db` as a side effect.
- **Categorical chi-square drift detection missed shifts when sample sizes differed** (#28).
  It now compares unequal sample sizes instead of silently reporting no drift.

### Changed
- Label fold scores used for tuning in model cards, the CLI and Studio, and
  point readers to the out-of-time holdout for evaluation.
- `fit_temporal` now scores the most recent walk-forward folds, so reported
  metrics may change when `n_splits` limits the number of folds (#90).
- The distribution is renamed `autoxgboost` (an `autoxgboost` console script is added).
  The PyPI name `autoxgb` belongs to an unrelated project that also installs a top-level
  `autoxgb` package, so do not install both.
- `npm run build` in the Studio type-checks with `vue-tsc` first.
- `mypy src` is enforced in CI with a realistic configuration.
- `autoxgb serve` binds to `127.0.0.1` by default.
- `pandas<3` is pinned until the preprocessing is verified on pandas 3.
- The ruff configuration now targets py312 and lints `E,F,W,B`. `src` and `tests` pass.

### Removed
- Studio Chat and Pipelines views. Every call they made went to endpoints that were never
  implemented. Use the MCP server for conversational use; the Python `autoxgb.pipelines`
  module and the read-only `/api/pipelines` endpoints remain.
- Committed `node_modules`, runtime `data/` (SQLite database and uploaded CSVs), and
  internal planning documents.

## Pre-release history (0.1.0 to 0.5.0, 2025)

These versions were developed in a private repository. They were not tagged or
published; they are summarised here for context.

- **0.5.0**: temporal toolkit (`AutoLagSelector`, `SeasonalityDetector`,
  `TimeSeriesDecomposer`, `HolidayCalendar`, `AutoTemporalFeatures`,
  `TemporalForecaster` with quantile intervals, `WalkForwardValidator`,
  `TemporalMetrics`) and `autoxgb forecast`.
- **0.4.0**: domain templates (finance, retail, manufacturing, healthcare,
  logistics) with a `TemplateRegistry`, and narrative summaries.
- **0.3.0**: monitoring helpers: drift detection, performance monitoring, a
  retraining workflow, notifications and a simple model registry.
- **0.2.0**: reporting: `ModelCardGenerator`, `DatasetDiagnostics`,
  `BiasAnalyzer`.
- **0.1.0**: core engine: `AutoEncoder` preprocessing, `AutoXGBTrainer` with
  Optuna tuning, `ModelEvaluator`, `TimeSeriesSplitter`, `SHAPAnalyzer`, and the
  `train`, `validate` and `explain` commands.

## Links

- [GitHub Repository](https://github.com/esploro-group/autoxgb)
- [Documentation](https://github.com/esploro-group/autoxgb/tree/main/docs)
- [Issue Tracker](https://github.com/esploro-group/autoxgb/issues)
- [Roadmap](https://github.com/esploro-group/autoxgb/blob/main/docs/roadmap.md)
